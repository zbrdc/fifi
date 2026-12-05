//! Test-only capture of one global attention's inputs and exact output, for the derived
//! attention reference's holdout test (`family::step::derived_attention`).

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::Arc;

use super::cpu_attention::Heads;
use super::{Attention, LayerVisit};

pub(crate) struct Captured {
    pub visit: LayerVisit,
    /// The visit's next row: rows `0..position` exist, newest first in the deques.
    pub position: usize,
    pub heads: Heads,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub q: Vec<f32>,
    pub relative: Vec<f32>,
    pub table: Vec<f32>,
    pub sinks: Vec<f32>,
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
    /// The exact f32 output of the attention, before the output gate.
    pub exact: Vec<f32>,
}

/// One attention as its caller saw it.
pub(super) struct Observed<'a> {
    pub visit: LayerVisit,
    pub position: usize,
    pub heads: Heads,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub q: &'a [f32],
    pub relative: &'a [f32],
    pub table: &'a [f32],
    pub sinks: &'a [f32],
    pub keys: &'a VecDeque<Arc<Vec<f32>>>,
    pub values: &'a VecDeque<Arc<Vec<f32>>>,
    pub exact: &'a [f32],
}

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static LAST: RefCell<Option<Captured>> = const { RefCell::new(None) };
}

/// Records every following global attention and keeps the last one.
pub(crate) fn arm() {
    ARMED.with(|armed| armed.set(true));
}

/// Disarms the capture and returns the last attention recorded.
pub(crate) fn take() -> Option<Captured> {
    ARMED.with(|armed| armed.set(false));
    LAST.with_borrow_mut(|last| last.take())
}

pub(super) fn note(observed: Observed<'_>) {
    if observed.visit.attention != Attention::Global || !ARMED.with(Cell::get) {
        return;
    }
    let rows = |rows: &VecDeque<Arc<Vec<f32>>>| {
        rows.iter()
            .map(|row| row.as_ref().clone())
            .collect::<Vec<_>>()
    };
    let Observed {
        visit,
        position,
        heads,
        d_rel,
        rel_extent,
        q,
        relative,
        table,
        sinks,
        keys,
        values,
        exact,
    } = observed;
    LAST.with_borrow_mut(|last| {
        *last = Some(Captured {
            visit,
            position,
            heads,
            d_rel,
            rel_extent,
            q: q.to_vec(),
            relative: relative.to_vec(),
            table: table.to_vec(),
            sinks: sinks.to_vec(),
            keys: rows(keys),
            values: rows(values),
            exact: exact.to_vec(),
        });
    });
}
