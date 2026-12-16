//! The multi-device chunk driver: one prefill chunk through BOTH cards.
//!
//! The stage functions are the single-device chunk pipeline's, driven per
//! card over card-built [`ChunkRun`]s ([`ChunkModel::card`], the card
//! geometry, the card's inter slices).
//!
//! shortcut: this is a second chunk driver beside family/prefill/chunk_family.rs and
//! re-does chunk admission outside family/prefill/admission.rs; unify onto those when
//! the card stack moves past opt-in.
//!
//! Three ring operations per layer
//! make the cards' partial rows whole at the exact points a card's view
//! is narrower than the model's:
//!
//! 1. after the mixer stages, `Delta` holds the card's PARTIAL mixer
//!    output; one `exchange_sum` of `m * hidden` values gives both cards
//!    the full row `NormF` consumes.
//! 2. routing runs on card 0 and TWO/THREE small broadcasts carry the
//!    picks (`TopkId`, `TopkWeight`, `SharedGate`) so the cards can never
//!    disagree on a pick.
//! 3. after the MoE block, card 0's combine accumulated its partial into
//!    `Hidden` (residual included) while card 1 combined `To(Delta)`
//!    reading the permanent `Zero` row as its residual - one
//!    `exchange_sum` over the two slots writes
//!    `residual + sum(partials)` into both cards' `Hidden`.
//!
//! The embedding runs on card 0 (the table lives there) and one broadcast
//! carries the embedded rows to card 1's `Hidden`.
//!
//! Chunk rows are capped at `m * hidden <= MAX_VALUES` (2,048 rows at
//! hidden 2048): every exchange of a chunk is one ring sequence. The
//! driver is enqueue-only until the caller folds the status words.

use std::ffi::OsStr;

use crate::family::decode_step::{launch::Launch, layer_table::LayerTable};
use crate::family::state_words::Word;

use super::card_expert_timing::tiered_trace;
use super::{
    card_expert_timing::{self, RoutedTiming},
    card_step::CardStack,
    dims::{KvMode, StepDims},
    moe::MoeLayerWeights,
    prefill::ChunkRows,
    prefill::{
        ChunkBufs, ChunkModel, ChunkRun, ChunkViews, ChunkWeights, LayerCtx, LayerMoe, Q8Cursor,
        Stage, attn_flash, attn_out, attn_prep, attn_proj, chunk_attn_geometry, chunk_embed,
        chunk_route, combine_chunk_moe, delta_conv, delta_proj, delta_scan, kv8_segment_query_rows,
        kv8_use_segments, layer_stages, norm_a, norm_f, quant_a, quant_a_out, quant_d_out,
        run_chunk_routed, run_chunk_routed_timed, run_chunk_shared, ssm_out,
    },
    prefill_driver::{Kv8StagingPlan, PrefillArena, fixed_staging_rows},
    prefill_plan::{ChunkSlot, chunk_tensors_for},
    state::ResidentState,
};
use crate::family::decode_step::mixer_geometry::MixerGeometry;
use crate::{
    EngError,
    family::qwen::qwen36::host::MoeDims as HostMoeDims,
    kernels::cuda::peer_ring::{MAX_VALUES, RingMode},
    kernels::cuda::{
        DeviceBuffer, NativeWeight, plan_arena, prefill::attn_prefill::CPF_ATTN_PART_CAP,
    },
};

/// The largest chunk rows the driver accepts for this shape: every layer
/// sum is one ring sequence, and the transport caps a payload at
/// [`MAX_VALUES`] values.
pub(crate) fn max_chunk_rows(hidden: usize) -> usize {
    (MAX_VALUES / hidden).max(1)
}

fn observe_experts(p0: usize, trace: bool) -> bool {
    p0 == 0 && trace
}

fn observed_layers(count: usize) -> Vec<usize> {
    match count {
        0 => Vec::new(),
        1 => vec![0],
        _ => vec![0, count - 1],
    }
}

/// The experimental path is off when unset or zero. Reject malformed settings
/// rather than silently starting a different path from the one requested.
pub(super) fn configured_chunk_rows(
    value: Option<&OsStr>,
    hidden: usize,
) -> Result<Option<usize>, EngError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let rows = value
        .to_str()
        .and_then(|text| text.parse::<usize>().ok())
        .ok_or_else(|| {
            EngError::BadRequest("Q36_P2P_CHUNK must be a non-negative row count".into())
        })?;
    if rows == 0 {
        return Ok(None);
    }
    if hidden == 0 || hidden > MAX_VALUES {
        return Err(EngError::BadRequest(
            "card chunk: invalid hidden width".into(),
        ));
    }
    Ok(Some(rows.min(max_chunk_rows(hidden))))
}

/// The same mailbox also serves eager decode after each chunk.
pub(super) fn chunk_mailbox_values(
    rows: usize,
    hidden: usize,
    top_k: usize,
) -> Result<usize, EngError> {
    let values = rows
        .max(top_k.max(1))
        .checked_mul(hidden)
        .ok_or_else(|| EngError::MemoryPlan("card chunk: mailbox size overflow".into()))?;
    if values == 0 || values > MAX_VALUES {
        return Err(EngError::BadRequest(
            "card chunk: mailbox exceeds transport capacity".into(),
        ));
    }
    Ok(values)
}

fn chunk_budget(free: usize, needed: usize, floor: usize) -> Result<usize, EngError> {
    let budget = free.checked_sub(floor).ok_or_else(|| {
        EngError::MemoryPlan("card chunk: free VRAM is below the configured floor".into())
    })?;
    if needed > budget {
        return Err(EngError::MemoryPlan(format!(
            "card chunk: needs {needed} bytes but only {budget} are above the VRAM floor"
        )));
    }
    Ok(budget)
}

/// Admit the full candidate only; no staging is preferable to guessing a
/// smaller segment size without measurements for this card pair.
fn card_staging_plan(
    mode: KvMode,
    rows: usize,
    heads: usize,
    dim: usize,
    free: usize,
    floor: usize,
) -> Result<Option<Kv8StagingPlan>, EngError> {
    let budget = chunk_budget(free, 0, floor)?;
    if mode != KvMode::Int8G32 {
        return Ok(None);
    }
    let plan = Kv8StagingPlan::for_context(rows, heads, dim)?;
    Ok((plan.bytes <= budget).then_some(plan))
}

/// One card's chunk resources: its arena (the card's narrower slot plan)
/// and its chunk model (the card's weight views under the card geometry).
struct CardChunkCard {
    arena: PrefillArena,
    model: ChunkModel<'static, 'static>,
    moe: &'static [MoeLayerWeights<'static>],
    /// Per-LAYER persistent fp16 staging (one buffer per full-attention
    /// layer: its own K|V planes), filled incrementally across the chunks
    /// of one prefill job. `None` without Q36_P2P_CHUNK_STAGED: the
    /// arena's shared staging with its whole-prefix re-dequant runs instead.
    layer_staging: Option<LayerStaging>,
}

/// Persistent staging of one card: per-layer plane pairs plus each layer's
/// filled-through watermark. `Cell` so invalidation and watermark notes
/// need only a shared borrow.
struct LayerStaging {
    capacity: usize,
    planes: Vec<DeviceBuffer>,
    /// usize::MAX = invalid (reset or prefix import); fill [0, end) then.
    through: Vec<std::cell::Cell<usize>>,
}

impl LayerStaging {
    fn through(&self, ord: usize) -> Option<usize> {
        let v = self.through[ord].get();
        (v != usize::MAX).then_some(v)
    }
    fn note(&self, ord: usize, end: usize) {
        self.through[ord].set(end)
    }
    fn invalidate(&self) {
        for t in &self.through {
            t.set(usize::MAX)
        }
    }
}

/// The session's chunk resources, built once at start.
pub(crate) struct CardChunk {
    cards: Vec<CardChunkCard>,
    m_sess: usize,
    hidden: usize,
}

impl CardChunk {
    pub(super) fn invalidate_staging(&self) {
        for card in &self.cards {
            if let Some(staging) = &card.layer_staging {
                staging.invalidate();
            }
        }
    }

    pub(super) fn rows(&self) -> usize {
        self.m_sess
    }

    pub(super) fn set_inv_freqs(
        &mut self,
        inv_freqs: &[Option<&'static crate::kernels::cuda::DeviceBuffer>],
    ) {
        for (card, &inv_freq) in self.cards.iter_mut().zip(inv_freqs) {
            card.model.set_inv_freq(inv_freq);
        }
    }

    #[cfg(test)]
    pub(super) fn staging_for_test(&self) -> Result<Vec<Option<(usize, bool)>>, EngError> {
        self.cards
            .iter()
            .map(|card| {
                Ok(card
                    .arena
                    .kv8_staging()?
                    .map(|stage| (stage.plan.capacity, stage.segmented)))
            })
            .collect()
    }

    /// Whether each card carries the persistent per-layer fp16 staging
    /// (Q36_P2P_CHUNK_STAGED); the staged-parity test refuses to pass by
    /// accident when the flag did not take.
    #[cfg(test)]
    pub(super) fn layer_staged_for_test(&self) -> Vec<bool> {
        self.cards
            .iter()
            .map(|card| card.layer_staging.is_some())
            .collect()
    }
}

/// Builds both cards' chunk arenas and models. `m_chunk` is the chunk row
/// count (the caller checked `m_chunk <= max_chunk_rows(hidden)`; v1 uses
/// one fixed size, not the ladder).
/// The session's 'static weight views the chunk models borrow.
pub(crate) struct CardChunkInputs {
    /// The per-card loaded weights, leaked at start (`&'static [&'static CudaWeights]`).
    pub(crate) weights: &'static [&'static crate::family::project::cuda::CudaWeights],
    /// The embedding tensor's name in card 0's weights.
    pub(crate) embed_name: &'static str,
}

pub(super) fn build_card_chunk(
    stack: &'static CardStack,
    dims: &StepDims,
    table: &LayerTable,
    inputs: CardChunkInputs,
    options: &super::dims::StepOptions,
    m_chunk: usize,
) -> Result<CardChunk, EngError> {
    let persistent_staging = std::env::var_os("Q36_P2P_CHUNK_STAGED").is_some_and(|v| v == "1");
    build_card_chunk_with_stage_rows(
        stack,
        dims,
        table,
        inputs,
        options,
        m_chunk,
        fixed_staging_rows(options.context_tokens),
        persistent_staging,
    )
}

// The stage-row argument also lets the device fixture force a small stage and
// exercise segmented attention without allocating a 256K context. The
// persistent-staging argument (production reads Q36_P2P_CHUNK_STAGED once in
// build_card_chunk) lets the device parity test force both paths without
// touching the environment.
// Eight args: the last one exists so the device fixture can force staging
// on or off deterministically instead of racing an exported env var.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_card_chunk_with_stage_rows(
    stack: &'static CardStack,
    dims: &StepDims,
    table: &LayerTable,
    inputs: CardChunkInputs,
    options: &super::dims::StepOptions,
    m_chunk: usize,
    stage_rows: usize,
    persistent_staging: bool,
) -> Result<CardChunk, EngError> {
    let cards = stack.shards().len();
    let hidden = dims.shape.hidden;
    if hidden == 0 || hidden > MAX_VALUES {
        return Err(EngError::BadRequest(
            "card chunk: invalid hidden width".into(),
        ));
    }
    if m_chunk == 0 || m_chunk > max_chunk_rows(hidden) {
        return Err(EngError::BadRequest(format!(
            "card chunk: {m_chunk} rows is outside 1..={}",
            max_chunk_rows(hidden)
        )));
    }
    let a = &dims.shape.attn;
    let yarn = crate::family::yarn_policy::env_policy_for(
        "qwen35moe",
        a.rotary_dim,
        a.head_dim,
        f64::from(a.theta),
        super::super::settings::MODEL_MAX_CONTEXT as usize,
    )?;
    let mut out = Vec::with_capacity(cards);
    for card in 0..cards {
        let context = &stack.contexts()[card];
        let mut geometry = MixerGeometry::for_card(dims, stack.table(), card)?;
        geometry.apply_yarn(yarn.as_ref());
        let host_moe = HostMoeDims {
            inter: stack.table().expert_inter(card)?.len(),
            shared_inter: stack.table().shared_inter(card)?.len(),
            ..dims.shape.moe
        };
        let nsm = context.device_multiprocessors()?;
        let list = chunk_tensors_for(dims, &geometry, &host_moe, m_chunk, nsm)?;
        let tensors = list.iter().map(|(_, tensor)| *tensor).collect::<Vec<_>>();
        let needed = plan_arena(&tensors)?
            .total
            .checked_add(CPF_ATTN_PART_CAP)
            .ok_or_else(|| EngError::MemoryPlan("card chunk: arena size overflow".into()))?;
        let floor = super::pinned::min_free_after_load()?;
        let budget = chunk_budget(context.memory_info()?.free, needed, floor)?;
        // Build all cards' base arenas before spending any memory on optional
        // staging. In particular, two logical cards can share one device.
        let arena = PrefillArena::allocate_list(
            &stack.contexts()[card],
            &stack.streams()[card],
            list,
            (m_chunk, nsm, budget),
        )?;
        crate::family::mem::alloc_sampler::sample_with(
            "q36_prefill_arena",
            &[("prefill_arena_bytes", arena.bytes() as i64)],
        );
        chunk_budget(context.memory_info()?.free, 0, floor)?;
        // The card's own views, resolved exactly as the session resolves
        // them, then leaked for the chunk models' process lifetime.
        let weights_card_of = inputs.weights[card];
        let wanted: Vec<usize> = (0..table.len()).collect();
        let weights_card = super::mixer_weights::MixerWeights::new(
            &geometry,
            table,
            weights_card_of,
            &wanted,
            options.layout,
        )?;
        let moe_specs = super::resources::MoeSpecs::for_card(dims, stack.table(), card)?;
        let moe_card: &'static [MoeLayerWeights<'static>] = Box::leak(
            (0..table.len())
                .map(|layer| {
                    super::resources::moe_layer_weights(
                        table,
                        weights_card_of,
                        &moe_specs,
                        layer,
                        options.layout,
                    )
                })
                .collect::<Result<Vec<_>, EngError>>()?
                .into_boxed_slice(),
        );
        // Card 0 holds the embedding table; the other cards' models
        // reference it through card 0's leaked weights.
        let Some(crate::family::project::cuda::CudaWeight::Native { weight, .. }) =
            inputs.weights[0].get(inputs.embed_name)
        else {
            return Err(EngError::Checkpoint(format!(
                "card chunk: {} is not a native tensor",
                inputs.embed_name
            )));
        };
        let embed: &'static NativeWeight = weight;
        let weights = ChunkWeights::new(Box::leak(Box::new(weights_card)), moe_card, embed);
        let model = ChunkModel::card(
            Box::leak(Box::new(table.clone())),
            Box::leak(Box::new(geometry)),
            dims,
            weights,
            host_moe.inter,
            host_moe.shared_inter,
        )?;
        out.push(CardChunkCard {
            arena,
            model,
            moe: moe_card,
            layer_staging: None,
        });
    }

    if options.kv_mode == KvMode::Int8G32 {
        for (card, chunk_card) in out.iter_mut().enumerate() {
            let context = &stack.contexts()[card];
            let floor = super::pinned::min_free_after_load()?;
            let geometry = MixerGeometry::for_card(dims, stack.table(), card)?;
            if !persistent_staging && super::prefill::kv8_direct_prefill_active(context, &geometry)?
            {
                eprintln!(
                    "q36 cuda: card {card} KV8 direct tensor-core attention (no FP16 staging buffer)"
                );
                continue;
            }
            let plan = card_staging_plan(
                options.kv_mode,
                stage_rows,
                geometry.attn.heads_kv,
                geometry.attn.head_dim,
                context.memory_info()?.free,
                floor,
            )?;
            let Some(plan) = plan else {
                eprintln!("q36 cuda: card {card} KV8 staging not admitted; using tiled attention");
                continue;
            };
            // Validate the worst-case segment count and partial buffer before
            // opting in, just as the single-card fixed admission does.
            if plan.capacity < options.context_tokens
                && kv8_use_segments(m_chunk)
                && let Err(error) = kv8_segment_query_rows(
                    chunk_attn_geometry(&geometry, m_chunk),
                    options.context_tokens.div_ceil(plan.capacity),
                )
            {
                eprintln!("q36 cuda: card {card} KV8 staging plan refused: {error:?}");
                continue;
            }
            match chunk_card.arena.attach_kv8_staging(context, plan, true) {
                Ok(()) => {
                    chunk_budget(context.memory_info()?.free, 0, floor)?;
                    eprintln!(
                        "q36 cuda: card {card} KV8 staging: {} rows, {} bytes",
                        plan.capacity, plan.bytes
                    );
                }
                // A concurrent allocation can race the free-memory snapshot.
                // CUDA OOM is non-terminal; other errors must propagate.
                Err(EngError::MemoryPlan(error)) => {
                    context.ensure_usable()?;
                    chunk_budget(context.memory_info()?.free, 0, floor)?;
                    eprintln!("q36 cuda: card {card} KV8 staging allocation refused: {error}");
                }
                Err(error) => return Err(error),
            }
        }
    }
    // Admit optional persistent copies only after every card's shared staging
    // has been built. This also respects the floor when cards share a device.
    if persistent_staging {
        let layers = dims
            .shape
            .kinds
            .iter()
            .filter(|kind| **kind == crate::family::AttentionKind::Full)
            .count();
        for (card, chunk_card) in out.iter_mut().enumerate() {
            let Some(stage) = chunk_card.arena.kv8_staging()? else {
                continue;
            };
            let plan = stage.plan;
            let context = &stack.contexts()[card];
            let floor = super::pinned::min_free_after_load()?;
            let budget = chunk_budget(context.memory_info()?.free, 0, floor)?;
            let needed = layer_staging_bytes(plan.bytes, layers)?;
            if layers == 0 || needed > budget {
                continue;
            }
            let planes = (0..layers)
                .map(|_| context.allocate(plan.bytes))
                .collect::<Result<Vec<_>, _>>()?;
            chunk_budget(context.memory_info()?.free, 0, floor)?;
            chunk_card.layer_staging = Some(LayerStaging {
                capacity: plan.capacity,
                planes,
                through: vec![std::cell::Cell::new(usize::MAX); layers],
            });
        }
    }
    Ok(CardChunk {
        cards: out,
        m_sess: m_chunk,
        hidden,
    })
}

/// Runs one chunk of `tokens.len()` rows at base position `p0` through
/// both cards. It synchronizes and folds the status words before committing
/// the prefill; the caller poisons the session if any part fails.
pub(crate) fn run_card_chunk(
    stack: &CardStack,
    states: &mut [ResidentState],
    chunk: &CardChunk,
    tokens: &[u32],
    p0: usize,
) -> Result<(), EngError> {
    let cards = stack.shards().len();
    let m = tokens.len();
    let hidden = chunk.hidden;
    if m == 0 || m > chunk.m_sess || m > max_chunk_rows(hidden) {
        return Err(EngError::BadRequest(format!(
            "card chunk: {m} rows is outside 1..={}",
            chunk.m_sess.min(max_chunk_rows(hidden))
        )));
    }
    if cards == 0 || states.len() != cards || chunk.cards.len() != cards {
        return Err(EngError::BadRequest(
            "card chunk: card and state counts differ".into(),
        ));
    }
    let capacity = states[0].layout().kv.capacity;
    let end = p0
        .checked_add(m)
        .ok_or_else(|| EngError::ContextLimit("card chunk: position overflows".into()))?;
    if end > capacity {
        return Err(EngError::ContextLimit(format!(
            "card chunk: p0 {p0} + m {m} passes the context cap {capacity}"
        )));
    }
    let mut launches = Vec::with_capacity(cards);
    for card in 0..cards {
        launches.push(Launch {
            ctx: &stack.contexts()[card],
            stream: &stack.streams()[card],
        });
    }
    // Existing internal tracing opts in to two layers of the initial chunk only.
    // Make the bounded event set before opening any card's prefill state.
    let table = chunk.cards[0].model.table();
    let mut expert_timing = if observe_experts(p0, tiered_trace()) {
        let layers = observed_layers(table.len());
        if layers.is_empty() {
            return Err(EngError::BadRequest(
                "P2P expert timing: no layer to observe".into(),
            ));
        }
        let mut sampled = Vec::with_capacity(layers.len());
        for layer in layers {
            let mut timing = Vec::with_capacity(cards);
            for launch in &launches {
                timing.push(RoutedTiming::new(launch.ctx)?);
            }
            sampled.push((layer, timing));
        }
        Some(sampled)
    } else {
        None
    };
    // The state prelude before any immutable borrow: begin and clear on
    // every card, then the runs borrow the states immutably.
    for (card, state) in states.iter_mut().enumerate() {
        state.begin_prefill()?;
        state.clear_prefill_status(&stack.streams()[card])?;
    }
    let mut views = Vec::with_capacity(cards);
    let mut bufs = Vec::with_capacity(cards);
    for card in 0..cards {
        let v = ChunkViews::new_card(
            chunk.cards[card].arena.list(),
            chunk.cards[card].arena.arena(),
        )?;
        let b = ChunkBufs::new(
            v.clone(),
            chunk.cards[card]
                .arena
                .part()
                .range(0, chunk.cards[card].arena.part_bytes())?,
            chunk.cards[card].arena.nsm(),
            chunk.m_sess,
        )?
        .with_kv8_staging(chunk.cards[card].arena.kv8_staging()?);
        // The ids upload is the one blocking write per chunk, as in the
        // single-device driver.
        let ids = v.get(ChunkSlot::IdsTok)?;
        let bytes: Vec<u8> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
        ids.buffer()
            .write_at(&stack.streams()[card], ids.offset(), &bytes)?;
        views.push(v);
        bufs.push(b);
    }
    // The runs borrow the states, the models and this call's bufs under
    // one lifetime; everything they touch outlives the runs vector.
    let mut runs = Vec::with_capacity(cards);
    for card in 0..cards {
        let rows = ChunkRows::new(p0, m, capacity, chunk.m_sess)?;
        runs.push(ChunkRun::new(
            &states[card],
            &chunk.cards[card].model,
            &bufs[card],
            rows,
        )?);
    }
    // The embedded rows: card 0 embeds into Hidden, one broadcast to the
    // other cards' Hidden.
    let status: Vec<_> = (0..cards)
        .map(|card| states[card].word(Word::PrefillStatus))
        .collect::<Result<_, EngError>>()?;
    chunk_embed(&launches[0], &runs[0], status[0])?;
    if cards > 1 {
        let src = views[0].get(ChunkSlot::Hidden)?;
        let outs: Vec<_> = (0..cards)
            .map(|card| views[card].get(ChunkSlot::Hidden))
            .collect::<Result<_, EngError>>()?;
        stack.broadcast(0, src, &outs, &status, m * hidden)?;
    }
    // The layer walk.
    for layer in 0..table.len() {
        let slot = table.slot(layer)?;
        run_card_chunk_layer(
            &LayerDrive {
                stack,
                chunk,
                runs: &runs,
                views: &views,
                launches: &launches,
                status: &status,
                m,
                hidden,
            },
            layer,
            slot.kind,
            slot.ordinal,
            expert_timing.as_mut().and_then(|timings| {
                timings
                    .iter_mut()
                    .find(|(sampled_layer, _)| *sampled_layer == layer)
                    .map(|(_, cards)| cards.as_mut_slice())
            }),
        )?;
    }
    // The close, per card: join the stream, read the prefill status word,
    // and revalidate the book over the committed rows. A non-zero status
    // poisons through the book's own rule.
    for (stream, state) in stack.streams().iter().zip(states.iter_mut()) {
        let read = state
            .read_prefill_status(stream)
            .inspect_err(|_| state.poison())?;
        state
            .revalidate(stream, end, read)
            .inspect_err(|_| state.poison())?;
    }
    if let Some(timing) = expert_timing.as_deref() {
        card_expert_timing::report(timing, m).inspect_err(|_| {
            for state in states.iter_mut() {
                state.poison();
            }
        })?;
    }
    Ok(())
}

struct LayerDrive<'a, 'b, 'r, 'w>
where
    'b: 'r,
{
    stack: &'a CardStack,
    chunk: &'a CardChunk,
    runs: &'a [ChunkRun<'r, 'w>],
    views: &'a [ChunkViews<'b>],
    launches: &'a [Launch<'a>],
    status: &'a [crate::kernels::cuda::DeviceRange<'b>],
    m: usize,
    hidden: usize,
}

fn run_card_chunk_layer(
    drive: &LayerDrive<'_, '_, '_, '_>,
    layer: usize,
    kind: crate::family::AttentionKind,
    ordinal: usize,
    mut timing: Option<&mut [RoutedTiming]>,
) -> Result<(), EngError> {
    let LayerDrive {
        stack,
        chunk,
        runs,
        views,
        launches,
        status,
        m,
        hidden,
    } = drive;
    let (m, hidden) = (*m, *hidden);
    let cards = stack.shards().len();
    let stages = layer_stages(kind)?;
    for stage in stages {
        match stage {
            Stage::NormF => {
                // The mixer output exchange precedes the norm that reads it.
                exchange_slot(stack, views, status, ChunkSlot::Delta, m * hidden)?;
                for card in 0..cards {
                    let ctx = layer_ctx(launches, chunk, status, card, layer, kind, ordinal)?;
                    norm_f(&runs[card], &ctx)?;
                }
            }
            Stage::Route => {
                // Card 0 routes; the picks broadcast to every card.
                {
                    let ctx = layer_ctx(launches, chunk, status, 0, layer, kind, ordinal)?;
                    chunk_route(&runs[0], &ctx)?;
                }
                for slot in [
                    ChunkSlot::TopkId,
                    ChunkSlot::TopkWeight,
                    ChunkSlot::SharedGate,
                ] {
                    let src = views[0].get(slot)?;
                    let outs: Vec<_> = (0..cards)
                        .map(|card| views[card].get(slot))
                        .collect::<Result<_, EngError>>()?;
                    let count = match slot {
                        ChunkSlot::TopkId | ChunkSlot::TopkWeight => {
                            m * chunk.cards[0].model.moe_dims().top_k
                        }
                        _ => m,
                    };
                    // Consecutive broadcasts have one publisher, so the
                    // publisher's stream alone cannot prove the other cards
                    // consumed a parity slot before it is reused. Join every
                    // consumer here even when the eager path's optional
                    // broadcast synchronization is off.
                    stack.broadcast_synchronized(0, src, &outs, status, count)?;
                }
            }
            Stage::Moe => {
                // The shared expert and the routed GEMMs per card, then
                // the asymmetric combine and the Hidden exchange.
                for card in 0..cards {
                    let io = moe_io(&runs[card], &status[card], m)?;
                    run_chunk_shared(&launches[card], &chunk.cards[card].moe[layer], &io)?;
                    if let Some(timing) = timing.as_deref_mut() {
                        run_chunk_routed_timed(
                            &launches[card],
                            &chunk.cards[card].moe[layer],
                            &io,
                            Some(&mut timing[card]),
                        )?;
                    } else {
                        run_chunk_routed(&launches[card], &chunk.cards[card].moe[layer], &io)?;
                    }
                    if card == 0 {
                        combine_chunk_moe(&launches[card], &io)?;
                    } else {
                        // The partial alone: combine into the dead Delta
                        // row reading the permanent Zero row as residual.
                        let zero = views[card].get(ChunkSlot::Zero)?;
                        let delta = views[card].get(ChunkSlot::Delta)?;
                        launches[card].ctx.moe_combine(
                            launches[card].stream,
                            crate::kernels::cuda::resident::moe_combine::CombineCall {
                                shape: crate::family::decode_step::shapes::chunk_combine_shape(
                                    &io.dims, m,
                                ),
                                res: zero,
                                down: views[card].get(ChunkSlot::Down)?,
                                weights: views[card].get(ChunkSlot::TopkWeight)?,
                                shared: Some(
                                    crate::kernels::cuda::resident::moe_combine::SharedTerm {
                                        gate: views[card].get(ChunkSlot::SharedGate)?,
                                        row: views[card].get(ChunkSlot::ShOut)?,
                                    },
                                ),
                                out: crate::kernels::cuda::resident::moe_combine::CombineOut::To(
                                    delta,
                                ),
                            },
                        )?;
                    }
                }
                // Card 0 publishes Hidden (residual + partial), the others
                // Delta (partial alone): the sum is the correct new row.
                let partials: Vec<_> = (0..cards)
                    .map(|card| {
                        views[card].get(if card == 0 {
                            ChunkSlot::Hidden
                        } else {
                            ChunkSlot::Delta
                        })
                    })
                    .collect::<Result<_, EngError>>()?;
                let outs: Vec<_> = (0..cards)
                    .map(|card| views[card].get(ChunkSlot::Hidden))
                    .collect::<Result<_, EngError>>()?;
                stack.exchange_sum(&partials, &outs, status, m * hidden, RingMode::F32)?;
            }
            other => {
                // The card-local stages, driven on every card.
                for card in 0..cards {
                    let ctx = layer_ctx(launches, chunk, status, card, layer, kind, ordinal)?;
                    match other {
                        Stage::NormA => norm_a(&runs[card], &ctx)?,
                        Stage::QuantA => quant_a(&runs[card], &ctx)?,
                        Stage::DeltaProj => delta_proj(&runs[card], &ctx)?,
                        Stage::Conv => delta_conv(&runs[card], &ctx)?,
                        Stage::Scan => delta_scan(&runs[card], &ctx)?,
                        Stage::QuantDOut => quant_d_out(&runs[card], &ctx)?,
                        Stage::SsmOut => ssm_out(&runs[card], &ctx)?,
                        Stage::AttnProj => attn_proj(&runs[card], &ctx)?,
                        Stage::Prep => attn_prep(&runs[card], &ctx)?,
                        Stage::Flash => flash_stage(drive, card, &ctx)?,
                        Stage::QuantAOut => quant_a_out(&runs[card], &ctx)?,
                        Stage::AttnOut => attn_out(&runs[card], &ctx)?,
                        Stage::NormF | Stage::Route | Stage::Moe => unreachable!("handled above"),
                        // Tiered-chunk MoE split stages: only the single-card
                        // Q36_TIERED_CHUNK plan names them; a P2P plan never does.
                        Stage::MoeStart
                        | Stage::MoeShared
                        | Stage::MoeStage
                        | Stage::MoeScatter
                        | Stage::MoeBankUp
                        | Stage::MoeColdUp
                        | Stage::MoeSwiglu
                        | Stage::MoeGather
                        | Stage::MoeBankDown
                        | Stage::MoeColdDown
                        | Stage::MoeCombine => unreachable!("tiered chunk stage"),
                    }
                }
            }
        }
    }
    Ok(())
}

/// Stage 6 with persistent per-layer staging: dequant only the rows the
/// previous chunks of this job have not staged yet, then run the fp16
/// flash over the layer's planes. Beyond the staging capacity (or without
/// per-layer buffers) the legacy `attn_flash` runs instead.
fn flash_stage(
    drive: &LayerDrive<'_, '_, '_, '_>,
    card: usize,
    ctx: &super::prefill::LayerCtx<'_, '_>,
) -> Result<(), EngError> {
    let run = &drive.runs[card];
    let end = run.rows_end();
    let Some(staging) = drive.chunk.cards[card].layer_staging.as_ref() else {
        return attn_flash(run, ctx);
    };
    if end > staging.capacity {
        return attn_flash(run, ctx);
    }
    let ordinal = ctx.ord;
    let start = staging_refill_start(staging.through(ordinal), run.rows_start());
    if start < end {
        stage_new_rows(run, ctx, staging, ordinal, start, end)?;
    }
    let planes = staging_plane_ranges(staging, ordinal)?;
    super::prefill::attn_flash_fp16(run, ctx, staging.capacity, planes)?;
    staging.note(ordinal, end);
    Ok(())
}

fn layer_staging_bytes(plane_pair: usize, layers: usize) -> Result<usize, EngError> {
    plane_pair
        .checked_mul(layers)
        .ok_or_else(|| EngError::MemoryPlan("card chunk: layer staging size overflow".into()))
}

fn staging_refill_start(through: Option<usize>, chunk_start: usize) -> usize {
    through.filter(|filled| *filled <= chunk_start).unwrap_or(0)
}

fn staging_plane_ranges<'s>(
    staging: &'s LayerStaging,
    ordinal: usize,
) -> Result<[crate::kernels::cuda::DeviceRange<'s>; 2], EngError> {
    let buffer = staging
        .planes
        .get(ordinal)
        .ok_or_else(|| EngError::BadRequest("card chunk: staging layer is out of range".into()))?;
    let half = buffer.bytes() / 2;
    Ok([buffer.range(0, half)?, buffer.range(half, half)?])
}

/// Dequants cache rows [start, end) into the layer's planes AT THE ROW
/// OFFSET. kv8_dequant_segment's origin shifts only the SOURCE read; its
/// OUT always writes [0, rows), so the OUT range is sliced to start at
/// the `start` plane row. A whole-prefix refill when the watermark is
/// invalid.
fn stage_new_rows(
    run: &ChunkRun<'_, '_>,
    ctx: &super::prefill::LayerCtx<'_, '_>,
    staging: &LayerStaging,
    ordinal: usize,
    start: usize,
    end: usize,
) -> Result<(), EngError> {
    let a = run.card_attn_geom();
    let planes = staging_plane_ranges(staging, ordinal)?;
    let rows = end - start;
    let row_bytes = planes[0].bytes() / staging.capacity;
    for (codes, scales, out) in [
        (
            crate::family::decode_step::state_layout::Plane::K,
            crate::family::decode_step::state_layout::Plane::KScales,
            planes[0],
        ),
        (
            crate::family::decode_step::state_layout::Plane::V,
            crate::family::decode_step::state_layout::Plane::VScales,
            planes[1],
        ),
    ] {
        let out = out
            .buffer()
            .range(out.offset() + start * row_bytes, rows * row_bytes)?;
        ctx.launch.ctx.kv8_dequant_segment(
            ctx.launch.stream,
            crate::kernels::cuda::prefill::kv8_dequant::Kv8DequantCall {
                shape: crate::kernels::cuda::prefill::kv8_dequant::Kv8DequantShape {
                    capacity: run.run_kv_capacity(),
                    rows,
                    n_kv_head: a.heads_kv,
                    head_dim: a.head_dim,
                },
                codes: run.run_kv_plane(ctx.ord, codes)?,
                scales: run.run_kv_plane(ctx.ord, scales)?,
                out,
            },
            start,
        )?;
    }
    Ok(())
}

fn layer_ctx<'a, 'b, 'w>(
    launches: &'a [Launch<'a>],
    chunk: &'a CardChunk,
    status: &'b [crate::kernels::cuda::DeviceRange<'b>],
    card: usize,
    layer: usize,
    kind: crate::family::AttentionKind,
    ordinal: usize,
) -> Result<LayerCtx<'a, 'w>, EngError>
where
    'b: 'a,
{
    let weights = chunk.cards[card]
        .model
        .weights()
        .mixer()
        .layer_weights(layer)?;
    let moe = LayerMoe::Native(&chunk.cards[card].moe[layer]);
    Ok(LayerCtx {
        launch: &launches[card],
        weights,
        moe,
        ord: ordinal,
        layer,
        kind,
        status: status[card],
        q8x: Q8Cursor::default(),
    })
}

fn exchange_slot(
    stack: &CardStack,
    views: &[ChunkViews<'_>],
    status: &[crate::kernels::cuda::DeviceRange<'_>],
    slot: ChunkSlot,
    count: usize,
) -> Result<(), EngError> {
    let partials: Vec<_> = (0..views.len())
        .map(|card| views[card].get(slot))
        .collect::<Result<_, EngError>>()?;
    let outs = partials.clone();
    stack.exchange_sum(&partials, &outs, status, count, RingMode::F32)
}

fn moe_io<'b>(
    run: &'b ChunkRun<'_, '_>,
    status: &'b crate::kernels::cuda::DeviceRange<'b>,
    m: usize,
) -> Result<super::prefill::MoeChunkIo<'b>, EngError> {
    Ok(super::prefill::MoeChunkIo {
        m,
        dims: run.model().model_dims_at(m),
        x2: run.v(ChunkSlot::X2)?,
        ids: run.v(ChunkSlot::TopkId)?,
        weights: run.v(ChunkSlot::TopkWeight)?,
        shared_gate: run.v(ChunkSlot::SharedGate)?,
        h: run.v(ChunkSlot::Hidden)?,
        status: *status,
        scratch: run.views(),
    })
}

#[cfg(test)]
mod config_tests {
    use super::{
        KvMode, MAX_VALUES, card_staging_plan, chunk_budget, chunk_mailbox_values,
        configured_chunk_rows, observe_experts, observed_layers,
    };
    use std::ffi::OsStr;

    #[test]
    fn expert_trace_is_opt_in_and_limited_to_initial_chunk() {
        assert!(!observe_experts(0, false));
        assert!(observe_experts(0, true));
        assert!(!observe_experts(1, true));
        assert!(!observe_experts(1024, true));
        assert_eq!(observed_layers(0), Vec::<usize>::new());
        assert_eq!(observed_layers(1), vec![0]);
        assert_eq!(observed_layers(60), vec![0, 59]);
    }

    #[test]
    fn chunk_setting_is_explicit_and_bounded() {
        assert_eq!(configured_chunk_rows(None, 2048).unwrap(), None);
        assert_eq!(
            configured_chunk_rows(Some(OsStr::new("0")), 2048).unwrap(),
            None
        );
        assert_eq!(
            configured_chunk_rows(Some(OsStr::new("1")), 2048).unwrap(),
            Some(1)
        );
        assert_eq!(
            configured_chunk_rows(Some(OsStr::new("256")), 2048).unwrap(),
            Some(256)
        );
        assert_eq!(
            configured_chunk_rows(Some(OsStr::new("1024")), 2048).unwrap(),
            Some(1024)
        );
        assert_eq!(
            configured_chunk_rows(Some(OsStr::new("2048")), 2048).unwrap(),
            Some(2048)
        );
        assert_eq!(
            configured_chunk_rows(Some(OsStr::new("9999")), 2048).unwrap(),
            Some(2048)
        );
        for value in ["", "-1", "auto", " 256"] {
            assert!(configured_chunk_rows(Some(OsStr::new(value)), 2048).is_err());
        }
        assert!(configured_chunk_rows(Some(OsStr::new("1")), 0).is_err());
        assert!(configured_chunk_rows(Some(OsStr::new("1")), MAX_VALUES + 1).is_err());
    }

    #[test]
    fn mailbox_covers_both_chunk_sums_and_eager_decode() {
        assert_eq!(chunk_mailbox_values(1, 2048, 8).unwrap(), 8 * 2048);
        assert_eq!(chunk_mailbox_values(256, 2048, 8).unwrap(), 256 * 2048);
        assert_eq!(chunk_mailbox_values(512, 2048, 8).unwrap(), 512 * 2048);
        assert_eq!(chunk_mailbox_values(1024, 2048, 8).unwrap(), MAX_VALUES / 2);
        assert_eq!(chunk_mailbox_values(2048, 2048, 8).unwrap(), MAX_VALUES);
        assert!(chunk_mailbox_values(2049, 2048, 8).is_err());
        assert!(chunk_mailbox_values(usize::MAX, 2, 8).is_err());
    }

    #[test]
    fn chunk_admission_preserves_the_free_vram_floor() {
        assert_eq!(chunk_budget(100, 30, 70).unwrap(), 30);
        assert!(chunk_budget(99, 30, 70).is_err());
        assert!(chunk_budget(69, 0, 70).is_err());
    }

    #[test]
    fn card_staging_respects_shard_geometry_and_live_floor() {
        let bytes = 131_072 * 2 * 256 * 4;
        let floor = 100;
        let plan = card_staging_plan(KvMode::Int8G32, 131_072, 2, 256, floor + bytes, floor)
            .unwrap()
            .unwrap();
        assert_eq!((plan.capacity, plan.bytes), (131_072, bytes));
        assert!(
            card_staging_plan(KvMode::Int8G32, 131_072, 2, 256, floor + bytes - 1, floor)
                .unwrap()
                .is_none()
        );
        assert!(
            card_staging_plan(KvMode::Fp16, 131_072, 2, 256, floor + bytes, floor)
                .unwrap()
                .is_none()
        );
        assert!(card_staging_plan(KvMode::Int8G32, 1, 2, 256, floor - 1, floor).is_err());
        assert!(card_staging_plan(KvMode::Int8G32, usize::MAX, 2, 256, usize::MAX, 0).is_err());
    }
}

#[cfg(test)]
mod incremental_staging_tests {
    use super::*;

    #[test]
    fn admission_counts_every_layer_and_checks_overflow() {
        assert_eq!(layer_staging_bytes(1024, 8).unwrap(), 8192);
        assert_eq!(layer_staging_bytes(1024, 0).unwrap(), 0);
        assert!(layer_staging_bytes(usize::MAX, 2).is_err());
        assert!(chunk_budget(9000, layer_staging_bytes(1024, 8).unwrap(), 1000).is_err());
    }

    #[test]
    fn refill_handles_continuation_gaps_and_rewinds() {
        assert_eq!(staging_refill_start(None, 512), 0);
        assert_eq!(staging_refill_start(Some(512), 512), 512);
        assert_eq!(staging_refill_start(Some(256), 512), 256);
        assert_eq!(staging_refill_start(Some(768), 512), 0);
    }

    #[test]
    fn reset_invalidates_every_layer_watermark() {
        let stage = LayerStaging {
            capacity: 1024,
            planes: vec![],
            through: vec![std::cell::Cell::new(usize::MAX); 2],
        };
        assert_eq!(stage.through(0), None);
        stage.note(0, 512);
        stage.note(1, 256);
        assert_eq!(stage.through(0), Some(512));
        stage.invalidate();
        assert_eq!(stage.through(0), None);
        assert_eq!(stage.through(1), None);
    }
}
