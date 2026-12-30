//! Staged GGUF token feed for the Flash-Next CUDA driver.
//!
//! A token's n-gram rows come from a table of hundreds of millions of rows on local NVMe. A hash
//! picks their places, so the page cache holds few of them. Read one behind the other, each costs a
//! disk access. The feed plans the token's rows first and asks the kernel for them
//! ([`NgramRowSource::read_ahead`]). It then reads the embedding row while they arrive, then the
//! rows themselves. The result is one wait for the token instead of sixteen.

use std::{cell::RefCell, collections::VecDeque, rc::Rc};

use super::{
    GgufModel,
    ngram::GgufNgramRows,
    ple_weights::GgufPleWeights,
    projector::{HostProjector, HostWeight},
};
use crate::{
    EngError,
    family::{
        project::Projector,
        qwen::flash_next::{
            cuda::{
                driver::{StartVectors, TokenFeeds, TokenFeedsFork},
                ple_feed::NgramRowSource,
            },
            ple::{self, PleState},
            step::ModelShape,
        },
    },
};

struct Pending {
    token: u32,
    rows: Vec<(u32, Vec<f32>)>,
}

/// Rows gathered before device work. Linear projections still use the mapped projector.
struct CachedProjector<'a, 'b> {
    inner: &'a mut HostProjector<'b>,
    table: &'a HostWeight,
    rows: &'a [(u32, Vec<f32>)],
    next: usize,
}

impl Projector for CachedProjector<'_, '_> {
    type Weight = HostWeight;
    fn linear(&mut self, w: &HostWeight, x: &[f32]) -> Result<Vec<f32>, EngError> {
        self.inner.linear(w, x)
    }
    fn expert_linear(
        &mut self,
        w: &HostWeight,
        expert: u32,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.inner.expert_linear(w, expert, x)
    }
    fn rows(&mut self, table: &HostWeight, rows: &[u32]) -> Result<Vec<f32>, EngError> {
        if !std::ptr::eq(table, self.table) || rows.len() != 1 {
            return Err(EngError::BadRequest(
                "GGUF PLE cached table mismatch".into(),
            ));
        }
        let (id, values) = self
            .rows
            .get(self.next)
            .ok_or_else(|| EngError::BadRequest("GGUF PLE cached row missing".into()))?;
        if *id != rows[0] {
            return Err(EngError::BadRequest("GGUF PLE cached row mismatch".into()));
        }
        self.next += 1;
        Ok(values.clone())
    }
}

/// The weights and reader shared by every session's GGUF token feed. One card model loads one copy
/// of the PLE matrices and one projector. Sessions own only their PLE state and pending rows.
struct GgufFeedShared<'a> {
    weights: GgufPleWeights,
    projector: RefCell<HostProjector<'a>>,
    table: &'a GgufNgramRows,
    /// Whether the feed asks for a token's rows ahead of reading them. Off only in a
    /// measurement that times the reads without the hint.
    read_ahead: bool,
}

pub(in super::super::super) struct GgufTokenFeeds<'a> {
    shared: Rc<GgufFeedShared<'a>>,
    shape: ModelShape,
    state: PleState,
    pending: VecDeque<Pending>,
}

impl<'a> GgufTokenFeeds<'a> {
    fn with_read_ahead(
        model: &'a GgufModel,
        ngram: &'a GgufNgramRows,
        threads: usize,
        read_ahead: bool,
    ) -> Result<Self, EngError> {
        if !ngram.same_source(&model.ngram()?)? {
            return Err(EngError::BadRequest(
                "GGUF token feed n-gram source mismatch".into(),
            ));
        }
        let shape = model.config().model_shape()?;
        Ok(Self {
            shared: Rc::new(GgufFeedShared {
                weights: GgufPleWeights::load(model)?,
                projector: RefCell::new(HostProjector::new(&model.weights, ngram, threads)),
                table: ngram,
                read_ahead,
            }),
            state: PleState::new(&shape.ple),
            shape,
            pending: VecDeque::new(),
        })
    }

    pub(in super::super::super) fn new(
        model: &'a GgufModel,
        ngram: &'a GgufNgramRows,
        threads: usize,
    ) -> Result<Self, EngError> {
        Self::with_read_ahead(model, ngram, threads, true)
    }

    /// [`Self::new`] without the read-ahead hint: the feed's rows are read exactly as the hint
    /// never asked for them. For a measurement of what the hint saves.
    #[cfg(test)]
    pub(in super::super::super) fn without_read_ahead(
        model: &'a GgufModel,
        ngram: &'a GgufNgramRows,
        threads: usize,
    ) -> Result<Self, EngError> {
        Self::with_read_ahead(model, ngram, threads, false)
    }
}

impl TokenFeedsFork for GgufTokenFeeds<'_> {
    fn fork_fresh(&self) -> Self {
        Self {
            shared: Rc::clone(&self.shared),
            shape: self.shape,
            state: PleState::new(&self.shape.ple),
            pending: VecDeque::new(),
        }
    }
}

impl TokenFeeds for GgufTokenFeeds<'_> {
    fn begin(&mut self, token: u32) -> Result<StartVectors, EngError> {
        self.begin_chunk(&[token], false)
            .map(|mut v| v.pop().expect("one token"))
    }
    fn begin_chunk(
        &mut self,
        tokens: &[u32],
        _profile: bool,
    ) -> Result<Vec<StartVectors>, EngError> {
        let w = self.shared.weights.view();
        let mut history = self.state.history().to_vec();
        let mut pending = VecDeque::with_capacity(tokens.len());
        let mut starts = Vec::with_capacity(tokens.len());
        for &token in tokens {
            if token as usize >= self.shape.vocab {
                return Err(EngError::BadRequest("GGUF token outside vocabulary".into()));
            }
            // The rows first, so the kernel reads them while the embedding row is read.
            let plan = ple::plan_rows(&self.shape.ple, &w, &history, token)?;
            if self.shared.read_ahead {
                let wanted: Vec<u64> = plan.rows.iter().map(|&(_, row)| row as u64).collect();
                self.shared.table.read_ahead(&wanted);
            }
            let row = self
                .shared
                .projector
                .borrow_mut()
                .rows(&self.shared.weights.embed, &[token])?;
            if row.len() != self.shape.hyper.hidden() {
                return Err(EngError::BadRequest("GGUF embedding width mismatch".into()));
            }
            let stream = row.repeat(self.shape.hyper.branches());
            let mut rows = Vec::with_capacity(plan.rows.len());
            let mut embedding = Vec::new();
            for (table, local) in plan.rows {
                let values = self
                    .shared
                    .projector
                    .borrow_mut()
                    .rows(&w.shards[table], &[local])?;
                embedding.extend(values.iter().map(|x| x * w.weight_scale));
                rows.push((local, values));
            }
            starts.push(StartVectors {
                stream,
                ple_embedding: embedding,
            });
            pending.push_back(Pending { token, rows });
            history = plan.history;
        }
        self.pending = pending;
        Ok(starts)
    }
    fn ple_update(&mut self, token: u32, stream: &[f32]) -> Result<Vec<f32>, EngError> {
        // Match PackFeeds: consume matching rows before the fallible update. The driver
        // poisons an attempted step on failure; retry requires reset or resume.
        let pending = self
            .pending
            .pop_front_if(|p| p.token == token)
            .ok_or_else(|| EngError::BadRequest(format!("no GGUF PLE rows for token {token}")))?;
        let w = self.shared.weights.view();
        let mut inner = self.shared.projector.borrow_mut();
        let mut projector = CachedProjector {
            inner: &mut inner,
            table: &w.shards[0],
            rows: &pending.rows,
            next: 0,
        };
        let update = ple::step(
            &mut projector,
            &self.shape.ple,
            &w,
            &mut self.state,
            token,
            stream,
        )?;
        if projector.next != pending.rows.len() {
            return Err(EngError::BadRequest("unused GGUF PLE cached rows".into()));
        }
        Ok(update)
    }
    fn reset(&mut self) {
        self.pending.clear();
        self.state = PleState::new(&self.shape.ple);
    }
    fn ple_state(&self) -> Option<(&[u32], &[f32])> {
        Some((self.state.history(), self.state.ring_values()))
    }
    fn ple_resume(&mut self, history: &[u32], ring: &[f32]) -> Result<(), EngError> {
        self.pending.clear();
        self.state.resume(history, ring)
    }
}
