//! The host feeds of a token from the real pack: [`PackFeeds`] is the [`TokenFeeds`] of the driver.

use std::rc::Rc;

use super::{
    super::ple::RowPlan,
    driver::{FeedProfile, StartVectors, TokenFeeds},
    embedding::stream_row,
    feeds::RowReader,
    ple_feed::{Gathered, PleFeed, PleKeyValue},
};
use crate::{
    EngError,
    family::step::input_rows::{PendingTokenQueue, begin_serial_token, time_feed},
    weights::StreamedCheckpoint,
};

pub(in crate::family::qwen::flash_next) trait EmbeddingRows {
    fn stream_row(&self, token: u32) -> Result<Vec<f32>, EngError>;
}

struct PackEmbedding(&'static StreamedCheckpoint, usize, usize);

impl EmbeddingRows for PackEmbedding {
    fn stream_row(&self, token: u32) -> Result<Vec<f32>, EngError> {
        stream_row(self.0, token, self.1, self.2)
    }
}

pub(in crate::family::qwen::flash_next) struct PackFeeds {
    embedding: Box<dyn EmbeddingRows>,
    ple: PleFeed,
    pending: PendingTokenQueue<Gathered, RowPlan>,
    reader: Option<RowReader>,
    profile: Option<FeedProfile>,
    defer_ngram_reads: bool,
}

impl PackFeeds {
    pub(super) fn new(
        source: &'static StreamedCheckpoint,
        ple: PleFeed,
        hidden: usize,
        branches: usize,
        reader: Option<RowReader>,
    ) -> Self {
        Self::with_embedding(
            Box::new(PackEmbedding(source, hidden, branches)),
            ple,
            reader,
        )
    }

    pub(in crate::family::qwen::flash_next) fn with_embedding(
        embedding: Box<dyn EmbeddingRows>,
        ple: PleFeed,
        reader: Option<RowReader>,
    ) -> Self {
        Self {
            embedding,
            ple,
            pending: PendingTokenQueue::default(),
            reader,
            profile: None,
            defer_ngram_reads: false,
        }
    }

    /// Defers n-gram row reads from `begin` to `prepare_ple`/`ple_update`, issuing non-blocking
    /// `read_ahead` hints in `begin` so NVMe prefetch and decode overlap GPU layers `0..ple_layer`.
    pub(in crate::family::qwen::flash_next) fn defer_ngram_reads(mut self) -> Self {
        self.defer_ngram_reads = true;
        self
    }

    fn begin_bulk_chunk(
        &self,
        tokens: &[u32],
        reader: &RowReader,
        mut profile: Option<&mut FeedProfile>,
    ) -> Result<(Vec<StartVectors>, PendingTokenQueue<Gathered, RowPlan>), EngError> {
        let (plan, read) = time_feed(profile.as_mut().map(|p| &mut p.bulk_plan_submit), || {
            let plan = self.ple.plan_chunk(tokens)?;
            let read = reader.submit(&plan.all())?;
            Ok::<_, EngError>((plan, read))
        })?;
        let streams: Result<Vec<_>, _> =
            time_feed(profile.as_mut().map(|p| &mut p.token_embedding), || {
                tokens
                    .iter()
                    .map(|&t| self.embedding.stream_row(t))
                    .collect()
            });
        let block = Rc::new(time_feed(
            profile.as_mut().map(|p| &mut p.bulk_join),
            || read.wait(),
        )?);
        let streams = streams?;
        time_feed(profile.map(|p| &mut p.bulk_assembly), || {
            let mut starts = Vec::with_capacity(tokens.len());
            let mut pending = PendingTokenQueue::with_capacity(tokens.len());
            for ((&token, stream), ids) in tokens.iter().zip(streams).zip(plan.per_token) {
                starts.push(StartVectors {
                    stream,
                    ple_embedding: block.embedding(&ids, 1.0)?,
                });
                pending.push_ready(
                    token,
                    Gathered::Bulk {
                        ids,
                        block: Rc::clone(&block),
                    },
                );
            }
            Ok((starts, pending))
        })
    }
}

impl TokenFeeds for PackFeeds {
    fn begin(&mut self, token: u32) -> Result<StartVectors, EngError> {
        self.begin_chunk(&[token], false)
            .map(|mut starts| starts.pop().expect("one start"))
    }

    fn begin_chunk(
        &mut self,
        tokens: &[u32],
        profile: bool,
    ) -> Result<Vec<StartVectors>, EngError> {
        let mut timing = profile.then(|| self.profile.unwrap_or_default());
        if let Some(reader) = self.reader.as_ref().filter(|_| tokens.len() > 1) {
            let (starts, pending) = self.begin_bulk_chunk(tokens, reader, timing.as_mut())?;
            if let Some(t) = timing.as_mut() {
                t.bulk_rows += tokens.len();
            }
            if timing.is_some() {
                self.profile = timing;
            }
            self.pending = pending;
            return Ok(starts);
        }
        let mut starts = Vec::with_capacity(tokens.len());
        let mut pending = PendingTokenQueue::with_capacity(tokens.len());
        for (i, &token) in tokens.iter().enumerate() {
            let (te, tn) = timing.as_mut().map_or((None, None), |p| {
                (Some(&mut p.token_embedding), Some(&mut p.serial_ngram))
            });
            let (stream, ple_embedding) = begin_serial_token(
                self.defer_ngram_reads,
                token,
                &mut pending,
                || {
                    let plan = self.ple.plan_after(&tokens[..i], token)?;
                    let ids: Vec<u64> = plan.rows.iter().map(|&(_, r)| u64::from(r)).collect();
                    self.ple.rows().read_ahead(&ids);
                    Ok(plan)
                },
                || time_feed(te, || self.embedding.stream_row(token)),
                || time_feed(tn, || self.ple.chunk_embedding(&tokens[..i], token)),
            )?;
            starts.push(StartVectors {
                stream,
                ple_embedding,
            });
        }
        if let Some(t) = timing.as_mut() {
            t.serial_rows += tokens.len();
        }
        if timing.is_some() {
            self.profile = timing;
        }
        self.pending = pending;
        Ok(starts)
    }

    fn take_feed_profile(&mut self) -> Option<FeedProfile> {
        self.profile.take()
    }

    fn prepare_ple(&mut self, token: u32) -> Result<(), EngError> {
        let ple = &self.ple;
        self.pending.prepare_front(token, |plan| ple.gather(plan))
    }

    fn ple_update(&mut self, token: u32, stream: &[f32]) -> Result<Vec<f32>, EngError> {
        let ple = &self.ple;
        let rows = self.pending.take_with(token, |plan| ple.gather(plan))?;
        self.ple.update(token, &rows, stream)
    }

    fn set_ple_pair(&mut self, pair: PleKeyValue) -> Result<(), EngError> {
        self.ple.set_fixed(pair)
    }

    fn reset(&mut self) {
        self.profile = None;
        self.pending.clear();
        self.ple.reset();
    }

    fn ple_state(&self) -> Option<(&[u32], &[f32])> {
        Some(self.ple.state_parts())
    }

    fn ple_resume(&mut self, history: &[u32], ring: &[f32]) -> Result<(), EngError> {
        self.profile = None;
        self.pending.clear();
        self.ple.resume(history, ring)
    }
}

#[cfg(test)]
mod tests;
