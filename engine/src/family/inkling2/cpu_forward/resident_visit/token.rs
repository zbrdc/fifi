//! Whole-token transaction, driven by the shared walk over the Inkling recipe: the walk mixes,
//! seals and adds on the depth site, whose two planes alternate per pass (the plane a rewind
//! leaves is the bank of the next pass) and whose mark is the sealed prelude, and each visit's
//! relative attention and stacked routed experts run on the visit's arena. Sealed prelude, previous-pass bank, and each
//! visit's K/V rows and convolution state never cross PCIe during the chain. One coalesced readback
//! holds the logits and every status word. A committed token leaves the device
//! owning the rows; the host keeps cursors until an explicit event calls
//! [`TokenWorkspace::materialize`].
mod admission;
mod shadow;
use super::*;
use crate::family::inkling2::switches::Switch;
use crate::family::project::cuda::{CudaWeight, CudaWeights};
use crate::family::step::depth::{self as step_depth, Depth, DepthSite};
use crate::family::step::layout::StepStateLayout;
use crate::family::step::recipe::{Layer, Model, Walk};
use crate::family::step::replay::Replay;
use crate::family::step::rows::StepIo;
use crate::family::step::scratch::{Core, OnDevice, Widths};
use crate::family::step::state::State;
use crate::family::step::tail::Tail;
use crate::family::step::walk;
use crate::family::step::walk::Half;
use crate::kernels::cuda::resident::depth_attention::{MixCall, MixShape};
use crate::kernels::cuda::resident::step_params::{
    OFFSET_POS, OFFSET_STATUS, RESULT_PAIR_BYTES, ResultPair, STEP_PARAMS_BYTES, StepParams,
};
use crate::kernels::cuda::resident::word_rows::MAX_WORD_ROWS;
use crate::weights::GgufType;
pub(in crate::family::inkling2) use shadow::PREFILL_WORKSPACE_HEADROOM_BYTES;

/// Declines the whole-token path; the first decline of each reason is logged once per process.
fn declined<T>(reason: &'static str) -> Result<Option<T>, EngError> {
    static SEEN: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !seen.contains(&reason) {
        seen.push(reason);
        eprintln!("Inkling CUDA declined whole resident decode token: {reason}");
    }
    Ok(None)
}

struct Slot {
    w: Workspace,
    /// Journal copy of the arena status words that run up to `layout.log`.
    receipt: Region,
    status_bytes: usize,
}

/// What the host needs to adopt rows read back from the device.
pub(in super::super) struct Cursor<'a> {
    pub(super) states: &'a mut [VisitState],
    /// Committed rows: `0..position` are in each ring.
    pub(super) position: usize,
    /// Rows kept per convolution history.
    pub(super) past: usize,
    /// K/V ring capacity per visit slot.
    pub(super) capacities: &'a [usize],
}

/// What the shared walk drives the chain with beside the slots: the recipe, the sealed rows and
/// the plane of each visit, the walk's rows (the depth mixes land in `input`, the visits write
/// `core.mix_out` and `core.forward_out`), the depth queries by recipe name, and the depth
/// site's health word with its receipt in the journal.
struct Chain {
    layers: Vec<Layer>,
    blocks: Vec<usize>,
    planes: Vec<usize>,
    core: Core,
    state: State,
    queries: CudaWeights,
    input: DeviceBuffer,
    health: DeviceBuffer,
    receipt: Region,
}

impl Chain {
    fn open(f: &CpuForward, ctx: &CudaContext, receipt: Region) -> Result<Self, EngError> {
        use crate::family::inkling2::recipe;
        let h = f.hidden();
        let layers = recipe::layers(&f.spec);
        if layers.len() != f.visits.len() {
            return Err(bad("the recipe and the visits differ in length"));
        }
        // The rows the recipe names: the first row of a layer's attention queries and its MLP
        // query, once per weight layer.
        let mut queries = Vec::new();
        let mut seen = Vec::new();
        for visit in &f.visits {
            let layer = visit.weight_layer;
            if seen.contains(&layer) {
                continue;
            }
            seen.push(layer);
            let mut rows = vec![(
                "ffn",
                f.weights
                    .vec(&format!("model.llm.attn_res.mlp_queries.{layer}"), h)?,
            )];
            if let Some(query) = layer.checked_sub(1) {
                let name = format!("model.llm.attn_res.attn_queries.{query}");
                rows.push(("attn", f.weights.row(&name, 0, h)?));
            }
            for (half, row) in rows {
                let mut bytes = Vec::new();
                append(&mut bytes, &row);
                queries.push(CudaWeight::Raw {
                    name: format!("blk.{layer}.{half}_res_query.weight"),
                    ty: GgufType::F32,
                    buffer: ctx.upload(&bytes)?,
                });
            }
        }
        let device = OnDevice(ctx);
        let widths = Widths {
            rows: 1,
            hidden: h,
            streams: 1,
            proj: h,
            conv: h,
            read: h,
            product: h,
            vocab: 1,
            fixup: WORD,
        };
        let empty = StepStateLayout::empty(0)?;
        Ok(Self {
            blocks: step_depth::blocks(&layers),
            planes: step_depth::planes(&layers, 2),
            layers,
            core: Core::new(&device, widths)?,
            state: State::from_layout(&device, &empty)?,
            queries: CudaWeights::from_weights(queries)?,
            input: ctx.allocate(h * WORD)?,
            health: ctx.allocate(WORD)?,
            receipt,
        })
    }
}

/// One token's step for the shared walk: the depth site over the pass planes, and each visit's
/// relative attention and stacked routed experts on its arena.
struct ChainStep<'a> {
    f: &'a CpuForward,
    cuda: &'a GgufCuda,
    slots: &'a [Slot],
    chain: &'a Chain,
    depth: &'a [DeviceBuffer; 2],
    prelude: &'a DeviceBuffer,
    params: &'a DeviceBuffer,
    stream: &'a DeviceStream,
}

impl ChainStep<'_> {
    fn depth(&self) -> Depth<'_> {
        let h = self.f.hidden();
        Depth {
            width: h,
            capacity: self.depth[0].bytes() / (h * WORD) - 1,
            eps: MIX_EPS,
            states: &self.depth[0],
            bank: Some(&self.depth[1]),
            mark: Some(self.prelude),
            health: &self.chain.health,
        }
    }

    /// Visit `visit` on its plane, its bank the other plane, reading and writing the walk's rows.
    fn execution(&self, visit: usize) -> Result<Execution<'_>, EngError> {
        let slot = self
            .slots
            .get(visit)
            .ok_or_else(|| bad("the walk visits past the token chain"))?;
        let plane = *self
            .chain
            .planes
            .get(visit)
            .ok_or_else(|| bad("the walk visits past the token chain"))?;
        let depth = self.depth();
        let (d, b) = (depth.plane(plane)?, depth.bank(plane)?);
        let row = self.f.hidden() * WORD;
        let core = &self.chain.core;
        Ok(Execution {
            plan: &slot.w.plan,
            layout: &slot.w.layout,
            weights: &slot.w.weights,
            arena: &slot.w.arena,
            stream: self.stream,
            context: self.cuda.context(),
            shared: Some(Shared {
                depth: d.range(0, d.bytes())?,
                bank: b.range(0, b.bytes())?,
                pos: self.params.range(OFFSET_POS, WORD)?,
                walk: Some(WalkRows {
                    input: self.chain.input.range(0, row)?,
                    mix_out: core.mix_out.range(0, row)?,
                    forward_out: core.forward_out.range(0, row)?,
                }),
            }),
        })
    }
}

impl Model for ChainStep<'_> {
    fn family(&self) -> &'static str {
        "inkling2"
    }

    fn layers(&self) -> &[Layer] {
        &self.chain.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_> {
        StepIo {
            family: "inkling2",
            ctx: self.cuda.context(),
            stream: self.stream,
            weights: &self.chain.queries,
            derived: None,
            product_q8: &self.chain.core.read_q8,
            fixup: &self.chain.core.fixup,
            exact,
        }
    }

    fn core(&self) -> &Core {
        &self.chain.core
    }

    fn state(&self) -> &State {
        &self.chain.state
    }

    fn hidden(&self) -> usize {
        self.f.hidden()
    }

    fn eps(&self) -> f32 {
        self.f.math.rms_norm_eps
    }

    fn depth_bank(
        &self,
        visit: usize,
        half: Half,
    ) -> Result<Option<step_depth::BankRead<'_>>, EngError> {
        if half == Half::Mixer {
            self.execution(visit)?.bank_read()
        } else {
            Ok(None)
        }
    }

    fn relative(&self, visit: usize, _slot: usize, _n: usize, p0: usize) -> Result<(), EngError> {
        let ex = self.execution(visit)?;
        ex.attention(self.cuda, p0, ex.layout.attention_input)
    }

    fn stacked_routed(&self, visit: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
        self.execution(visit)?.forward(self.cuda, false)
    }

    fn depth_site(&self) -> Result<DepthSite<'_>, EngError> {
        Ok(DepthSite {
            depth: self.depth(),
            blocks: &self.chain.blocks,
            planes: &self.chain.planes,
            input: &self.chain.input,
        })
    }
}

/// Per-session captured CUDA graph state swapped atomically with [`AttentionKvPart`].
#[derive(Default)]
pub(crate) struct TokenGraphState {
    replay: Replay<()>,
    tail_replay: Replay<()>,
    tail_vocab: usize,
}

impl TokenGraphState {
    pub(crate) fn invalidate(&mut self) {
        self.replay = Replay::default();
        self.tail_replay = Replay::default();
        self.tail_vocab = 0;
    }
}

pub(crate) struct TokenWorkspace {
    // Captured CUDA graphs drop first, before any device buffers they reference.
    replay: Replay<()>,
    tail_replay: Replay<()>,
    tail_vocab: usize,
    slots: Vec<Slot>,
    chain: Chain,
    stream: DeviceStream,
    depth: [DeviceBuffer; 2],
    /// The depth site's mark: the states as the first pass's first visit found them.
    prelude: DeviceBuffer,
    tail: Tail,
    constants: DeviceBuffer,
    params: DeviceBuffer,
    scratch: DeviceBuffer,
    journal: DeviceBuffer,
    pinned: PinnedBuf,
    logits: Region,
    health: Region,
    pick: Region,
    /// Per slot: the arenas hold the histories of the slot's last committed token, so the next
    /// chain token skips the boot upload. Cleared when the host materializes rows.
    warm: Vec<bool>,
}

enum StepOut {
    Logits(Vec<f32>),
    Token(u32),
}

impl TokenWorkspace {
    fn layout(f: &CpuForward) -> Vec<crate::family::inkling2::recipe::Visit> {
        use crate::family::inkling2::recipe;
        recipe::token_layout(&recipe::layers(&f.spec))
    }

    fn eligible(cuda: &GgufCuda, v: LayerVisit, pos: usize, banked: bool) -> bool {
        if !banked {
            return cuda.resident_plain_supported(v, pos);
        }
        match v.attention {
            Attention::Local => cuda.resident_local_decode_supported(v, pos),
            Attention::Global => cuda.resident_global_supported(v, pos),
        }
    }

    pub(in super::super) fn open(
        f: &CpuForward,
        cuda: &GgufCuda,
        states: &[VisitState],
    ) -> Result<Option<Self>, EngError> {
        Self::open_limited(f, cuda, states, usize::MAX)
    }

    fn open_limited(
        f: &CpuForward,
        cuda: &GgufCuda,
        states: &[VisitState],
        limit: usize,
    ) -> Result<Option<Self>, EngError> {
        let h = f.hidden();
        let vocab = f.spec.unpadded_vocab_size as usize;
        if f.draft_window_enabled() || !f.taps.is_empty() {
            return Ok(None);
        }
        if !Self::valid_geometry(f, states) {
            return declined("the loop geometry is not one this workspace runs");
        }
        if !cuda.resident_head_supported([vocab, h]) {
            return declined("the output head has no resident GEMV");
        }
        let geometry = Self::layout(f);
        if f.visits.iter().any(|&v| {
            states[v.state_slot].position() != f.position || states[v.state_slot].is_resident()
        }) {
            // A resident state has no host rows to boot from; the host path materializes first.
            return Ok(None);
        }
        if f.visits
            .iter()
            .zip(&geometry)
            .any(|(&v, g)| !Self::eligible(cuda, v, f.position, g.3.is_some()))
        {
            return declined("a visit's attention has no resident decode at this position");
        }
        let Weights::Gguf(_) = &f.weights else {
            return Ok(None);
        };
        let ctx = cuda.context();
        if !Self::fits(f, cuda, &geometry, limit.min(ctx.memory_info()?.free))? {
            return declined("a layer has no resident kernel or the workspace does not fit");
        }
        let mut end = 0;
        let logits = reserve(&mut end, vocab);
        let health = reserve(&mut end, 4);
        let pick = reserve(&mut end, RESULT_PAIR_BYTES / WORD);
        let (mut slots, mut depth_bytes, mut cold_bytes) = (Vec::new(), 0, STEP_PARAMS_BYTES);
        for (&visit, (_, _, blocks, bank, _)) in f.visits.iter().zip(geometry) {
            let Some(w) = Workspace::open_geometry(f, cuda, visit, blocks, bank)? else {
                return declined("a visit workspace declined");
            };
            depth_bytes = depth_bytes.max(w.layout.depth.bytes);
            cold_bytes += w.layout.histories.iter().map(|r| r.bytes).sum::<usize>();
            let status_bytes = w.layout.log.start - w.layout.attention_status.start;
            let receipt = reserve(&mut end, status_bytes / WORD);
            slots.push(Slot {
                w,
                receipt,
                status_bytes,
            });
        }
        let mut c = Vec::new();
        for name in [
            "model.llm.embed_norm.weight",
            "model.llm.attn_res.output_query",
            "model.llm.norm.weight",
        ] {
            append(&mut c, &f.weights.vec(name, h)?);
        }
        let constants = ctx.upload(&c)?;
        let chain = Chain::open(f, ctx, reserve(&mut end, 1))?;
        let params = ctx.upload(&[0; STEP_PARAMS_BYTES])?;
        let depth = [ctx.allocate(depth_bytes)?, ctx.allocate(depth_bytes)?];
        let prelude = ctx.allocate(depth_bytes)?;
        let journal = ctx.allocate(end)?;
        let pinned = ctx.pinned_buf(end.max(cold_bytes))?;
        let scratch = ctx.allocate(2 * h * WORD)?;
        let had_embed = f.has_shared_embedding();
        let Some(embedding) = f.shared_embedding(ctx)? else {
            return declined("the embedding table has no device gather or no room");
        };
        let finish = (|| -> Result<Option<(Tail, DeviceStream)>, EngError> {
            let tail = Tail::new(ctx, embedding)?;
            let stream = ctx.stream()?;
            if ctx.memory_info()?.free
                < cuda
                    .token_growth_reserve(&f.spec, f.context)
                    .unwrap_or(usize::MAX)
            {
                return Ok(None);
            }
            Ok(Some((tail, stream)))
        })();
        let (tail, stream) = match finish {
            Ok(Some(pair)) => pair,
            Ok(None) => {
                if !had_embed {
                    f.release_unshared_embedding();
                }
                return declined("free device memory is under the expert growth reserve");
            }
            Err(err) => {
                if !had_embed {
                    f.release_unshared_embedding();
                }
                return Err(err);
            }
        };
        Ok(Some(Self {
            replay: Replay::default(),
            tail_replay: Replay::default(),
            tail_vocab: 0,
            warm: vec![false; slots.len()],
            slots,
            chain,
            stream,
            depth,
            prelude,
            tail,
            constants,
            params,
            scratch,
            journal,
            pinned,
            logits,
            health,
            pick,
        }))
    }

    pub(in super::super) fn ready(
        &self,
        cuda: &GgufCuda,
        states: &[VisitState],
        pos: usize,
    ) -> bool {
        self.slots.iter().all(|s| {
            let v = s.w.plan.visit;
            states[v.state_slot].position() == pos
                && Self::eligible(cuda, v, pos, s.w.plan.shape.banked)
        })
    }

    pub(in super::super) fn run(
        &mut self,
        f: &CpuForward,
        cuda: &GgufCuda,
        states: &[VisitState],
        id: u32,
    ) -> Result<Vec<f32>, EngError> {
        match self.run_step(f, cuda, states, id, None)? {
            StepOut::Logits(logits) => Ok(logits),
            StepOut::Token(_) => unreachable!("logits step returned token"),
        }
    }

    pub(in super::super) fn run_greedy(
        &mut self,
        f: &CpuForward,
        cuda: &GgufCuda,
        states: &[VisitState],
        id: u32,
        vocab: usize,
    ) -> Result<u32, EngError> {
        match self.run_step(f, cuda, states, id, Some(vocab))? {
            StepOut::Token(id) => Ok(id),
            StepOut::Logits(_) => unreachable!("greedy step returned logits"),
        }
    }

    fn run_step(
        &mut self,
        f: &CpuForward,
        cuda: &GgufCuda,
        states: &[VisitState],
        id: u32,
        greedy: Option<usize>,
    ) -> Result<StepOut, EngError> {
        debug_assert_eq!(self.logits.start, 0);
        debug_assert_eq!(self.logits.end(), self.health.start);
        let ctx = cuda.context();
        let h = f.hidden();
        let row = h * WORD;
        let token_id = i32::try_from(id).map_err(|_| bad("resident token id overflows"))?;
        let pos = i32::try_from(f.position).map_err(|_| bad("resident position overflows"))?;
        let step_params = StepParams::new(token_id, pos)?;
        let mut boot = Vec::new();
        let mut input = Vec::new();
        input.extend(step_params.to_bytes());
        for (slot, warm) in self.slots.iter().zip(&mut self.warm) {
            let w = &slot.w;
            let s = &states[w.plan.visit.state_slot];
            if std::mem::take(warm) && s.is_resident() {
                continue;
            }
            if s.is_resident() {
                return Err(bad("resident token rows have no device lineage"));
            }
            let at = input.len();
            for (region, history) in w
                .layout
                .histories
                .into_iter()
                .zip(s.resident_conv_histories())
            {
                let start = input.len();
                let past = w.plan.shape.widths.taps - 1;
                if history.len() > past
                    || history
                        .iter()
                        .any(|v| v.len() * WORD * past != region.bytes)
                {
                    return Err(bad("resident token history geometry differs"));
                }
                for v in history {
                    append(&mut input, v);
                }
                input.resize(start + region.bytes, 0);
            }
            boot.push((w, at, input.len() - at));
        }
        self.pinned.write(0, &input)?;
        if let Some(vocab) = greedy
            && self.tail_vocab != vocab
        {
            (self.tail_replay, self.tail_vocab) = (Replay::default(), vocab);
        }
        let mut replay = if greedy.is_some() {
            std::mem::take(&mut self.tail_replay)
        } else {
            std::mem::take(&mut self.replay)
        };
        let stream = &self.stream;
        let params = &self.params;
        let head = |i| self.health.device(&self.journal)?.slice(i * WORD, WORD);
        let queued = (|| {
            ctx.copy_from_pinned(
                stream,
                &mut self.pinned,
                0,
                params.range(0, STEP_PARAMS_BYTES)?,
            )?;
            for (w, at, bytes) in boot {
                ctx.copy_from_pinned(
                    stream,
                    &mut self.pinned,
                    at,
                    w.arena.range(w.layout.histories[0].start, bytes)?,
                )?;
            }
            let enqueue_body = || -> Result<(), EngError> {
                let statuses = self
                    .slots
                    .iter()
                    .map(|s| {
                        s.w.arena
                            .range(s.w.layout.attention_status.start, s.status_bytes)
                    })
                    .collect::<Result<Vec<_>, EngError>>()?;
                let cleared: Vec<_> = std::iter::once(params.range(OFFSET_STATUS, WORD))
                    .chain(std::iter::once(self.health.device(&self.journal)))
                    .chain(std::iter::once(self.chain.health.range(0, WORD)))
                    .chain(statuses.iter().copied().map(Ok))
                    .collect::<Result<_, EngError>>()?;
                for rows in cleared.chunks(MAX_WORD_ROWS) {
                    ctx.zero_word_rows(stream, rows)?;
                }
                let raw = self.scratch.range(0, row)?;
                self.tail.gather(ctx, stream, params, raw)?;
                ctx.enqueue_row_weighted_norm(
                    stream,
                    [
                        raw,
                        self.constants.range(0, row)?,
                        self.depth[0].range(0, row)?,
                        head(1)?,
                    ],
                    h,
                    f.math.rms_norm_eps,
                )?;
                let step = ChainStep {
                    f,
                    cuda,
                    slots: &self.slots,
                    chain: &self.chain,
                    depth: &self.depth,
                    prelude: &self.prelude,
                    params,
                    stream,
                };
                walk::visits(&mut Walk(&step), 1, f.position, |_, _| Ok(()))?;
                let last = self.slots.last().ok_or_else(|| bad("empty token chain"))?;
                let plane = *self
                    .chain
                    .planes
                    .last()
                    .ok_or_else(|| bad("empty token chain"))?;
                let shape = last.w.plan.shape;
                let blocks = shape.blocks + usize::from(shape.seal);
                let normed = self.scratch.range(row, row)?;
                ctx.depth_attention_mix(
                    stream,
                    MixCall {
                        state: self.depth[plane].range(0, row * (blocks + 1))?,
                        query: self.constants.range(row, row)?,
                        out: raw,
                        health: head(2)?,
                    },
                    MixShape {
                        first_block: 0,
                        blocks,
                        width: h,
                        eps: MIX_EPS,
                    },
                )?;
                ctx.enqueue_row_weighted_norm(
                    stream,
                    [raw, self.constants.range(row * 2, row)?, normed, head(3)?],
                    h,
                    f.math.rms_norm_eps,
                )?;
                cuda.enqueue_resident_head(
                    stream,
                    normed,
                    self.logits.device(&self.journal)?,
                    f.math.final_logit_softcapping,
                )?;
                if let Some(vocab) = greedy {
                    self.tail.pick(ctx, stream, &self.journal, vocab, params)?;
                }
                let mut receipts = self
                    .slots
                    .iter()
                    .zip(&statuses)
                    .map(|(s, &status)| Ok((status, s.receipt.device(&self.journal)?)))
                    .chain(std::iter::once(Ok((
                        self.chain.health.range(0, WORD)?,
                        self.chain.receipt.device(&self.journal)?,
                    ))))
                    .chain(std::iter::once(Ok((
                        params.range(OFFSET_STATUS, WORD)?,
                        head(0)?,
                    ))))
                    .collect::<Result<Vec<_>, EngError>>()?;
                if greedy.is_some() {
                    receipts.push((self.tail.result_range()?, self.pick.device(&self.journal)?));
                }
                for pairs in receipts.chunks(MAX_WORD_ROWS) {
                    ctx.copy_word_rows(stream, pairs)?;
                }
                Ok(())
            };
            cuda.fence_moe_heat_stream(stream)?;
            if Switch::ResidentTokenGraph.on() && !cuda.moe_heat_disables_graph() {
                let was_recorded = replay.recorded();
                let mut calls = 0usize;
                replay.run(ctx, stream, || {
                    if calls > 0 {
                        for s in &self.slots {
                            cuda.set_resident_cursor(s.w.plan.visit, Some(f.position));
                        }
                    }
                    calls += 1;
                    enqueue_body()
                })?;
                if calls == 0 {
                    for s in &self.slots {
                        cuda.set_resident_cursor(s.w.plan.visit, None);
                    }
                }
                let now_recorded = replay.recorded();
                cuda.record_moe_heat_graph_step(
                    !was_recorded && now_recorded,
                    was_recorded && calls == 0,
                );
            } else {
                enqueue_body()?;
            }
            let (read_start, read_len) = if greedy.is_some() {
                (self.health.start, self.journal.bytes() - self.health.start)
            } else {
                (0, self.journal.bytes())
            };
            ctx.copy_to_pinned(
                stream,
                self.journal.range(read_start, read_len)?,
                &mut self.pinned,
                read_start,
            )
        })();
        if greedy.is_some() {
            self.tail_replay = replay;
        } else {
            self.replay = replay;
        }
        self.pinned.synchronize_after_enqueue(stream, queued)?;
        let check = |span: Region| -> Result<(), EngError> {
            if span.read(&self.pinned)?.iter().any(|x| x.to_bits() != 0) {
                return Err(bad("resident token reported invalid device state"));
            }
            Ok(())
        };
        check(self.health)?;
        check(self.chain.receipt)?;
        for s in &self.slots {
            check(Region {
                start: s.receipt.start,
                bytes: s.status_bytes,
            })?;
        }
        cuda.on_moe_heat_step_end(stream, false)?;
        if greedy.is_some() {
            let mut pair = [0u8; RESULT_PAIR_BYTES];
            self.pinned.read(self.pick.start, &mut pair)?;
            let picked = ResultPair::from_bytes(pair).into_token()?;
            let id = u32::try_from(picked)
                .map_err(|_| bad("resident token pick produced negative id"))?;
            return Ok(StepOut::Token(id));
        }
        let logits = self.logits.read(&self.pinned)?;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(bad("resident head produced nonfinite logits"));
        }
        Ok(StepOut::Logits(logits))
    }

    /// Makes the device the owner of the committed rows. Call only after `run` returned its
    /// logits, so every status word and the fence passed before a host cursor moves.
    pub(in super::super) fn commit(
        &mut self,
        f: &CpuForward,
        cuda: &GgufCuda,
        states: &mut [VisitState],
    ) {
        for (index, s) in self.slots.iter().enumerate() {
            states[s.w.plan.visit.state_slot].advance_resident();
            cuda.publish_local_decode(s.w.plan.visit, f.position);
            self.warm[index] = true;
        }
    }

    /// Reads the four convolution histories (and optionally K/V rows when `include_kv` is true)
    /// of every resident visit back into the host state. Explicit events only: a snapshot, the
    /// host-orchestrated path, or a prefill after a chain token.
    pub(in super::super) fn materialize_with_kv(
        &mut self,
        cuda: &GgufCuda,
        cursor: Cursor<'_>,
        include_kv: bool,
    ) -> Result<(), EngError> {
        let Cursor {
            states,
            position,
            past,
            capacities,
        } = cursor;
        let arenas: Vec<usize> = self
            .slots
            .iter()
            .map(|s| s.w.plan.visit.state_slot)
            .collect();
        if states
            .iter()
            .enumerate()
            .any(|(slot, state)| state.is_resident() && !arenas.contains(&slot))
        {
            return Err(bad("resident visit rows have no token arena"));
        }
        let Some((_, attention)) = cuda.resident_attention() else {
            return Err(bad("resident visit rows have no device attention"));
        };
        for s in &self.slots {
            let slot = s.w.plan.visit.state_slot;
            if !states[slot].is_resident() {
                continue;
            }
            let kv = include_kv
                .then(|| attention.download_ring(&self.stream, slot, position))
                .transpose()?;
            let convs = self.read_slot_convs(s, position, past)?;
            states[slot].adopt_resident(kv, convs, (past, capacities[slot]));
        }
        self.warm.fill(false);
        Ok(())
    }

    /// Reads only the four tiny causal convolution histories of every resident visit back to the
    /// host, transitioning each visit to `ring_only` while keeping all K/V rows on the GPU.
    pub(crate) fn materialize_convs_only(
        &mut self,
        states: &mut [VisitState],
        position: usize,
        past: usize,
    ) -> Result<(), EngError> {
        for s in &self.slots {
            let slot = s.w.plan.visit.state_slot;
            if !states[slot].is_resident() {
                continue;
            }
            let convs = self.read_slot_convs(s, position, past)?;
            states[slot].adopt_resident_convs(convs, past);
        }
        self.warm.fill(false);
        Ok(())
    }

    fn read_slot_convs(
        &self,
        s: &Slot,
        position: usize,
        past: usize,
    ) -> Result<[Vec<Vec<f32>>; 4], EngError> {
        let rows = position.min(past);
        let mut histories = Vec::with_capacity(s.w.layout.histories.len());
        for region in s.w.layout.histories {
            let width = region.bytes / WORD / past;
            let mut bytes = vec![0u8; region.bytes];
            s.w.arena.read_at(&self.stream, region.start, &mut bytes)?;
            let plane: Vec<Vec<f32>> = bytes
                .chunks_exact(width * WORD)
                .take(rows)
                .map(|row| {
                    row.as_chunks::<WORD>()
                        .0
                        .iter()
                        .map(|w| f32::from_ne_bytes(*w))
                        .collect()
                })
                .collect();
            histories.push(plane);
        }
        Ok(<[Vec<Vec<f32>>; 4]>::try_from(histories).unwrap())
    }

    pub(crate) fn clear_warm(&mut self) {
        self.warm.fill(false);
    }

    /// Drops any captured CUDA graphs and clears warm flags when device buffers relocate
    /// (e.g. progressive global KV growth or contraction).
    pub(crate) fn invalidate_graphs(&mut self) {
        self.replay = Replay::default();
        self.tail_replay = Replay::default();
        self.warm.fill(false);
    }

    pub(crate) fn swap_graph_state(&mut self, other: &mut TokenGraphState) {
        std::mem::swap(&mut self.replay, &mut other.replay);
        std::mem::swap(&mut self.tail_replay, &mut other.tail_replay);
        std::mem::swap(&mut self.tail_vocab, &mut other.tail_vocab);
        self.warm.fill(false);
    }
}

#[cfg(test)]
mod materialize_tests;
#[cfg(test)]
mod refusal_tests;
#[cfg(test)]
mod shadow_tests;
#[cfg(test)]
mod tap_tests;
#[cfg(test)]
mod tests;
