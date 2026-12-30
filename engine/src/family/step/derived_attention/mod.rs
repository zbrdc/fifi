//! Independent CPU reference for attention over fitted KVQ pages.
//!
//! One query head against one KV head, in f64. Three partitions feed one stable softmax
//! ([`AttentionPartial`]): fitted pages scored in the compressed domain, precise resident rows
//! and the recent tail. A resident row replaces its compressed counterpart, and the tail skips
//! resident rows. With page pairs of disjoint row ranges, the reference attends every row once.
//! Exact rows come from the caller, so the reference owns no state geometry and assumes nothing
//! about placement or logical visits.

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) mod cuda_eval;
#[cfg(feature = "native-cuda")]
pub(crate) mod cuda_runtime;
pub(crate) mod fast_linear;
#[cfg(feature = "native-metal")]
pub(crate) mod metal_runtime;
pub(crate) mod page_batch;
pub(crate) mod runtime_policy;
#[cfg(test)]
mod tests;

use std::ops::Range;

use super::derived_state::{DerivedPage, Plane};
use crate::EngError;
use crate::family::kvq_codec::{self, Table, pack_perm};

/// Unnormalized attention statistics for ONE query head, with no sink yet.
/// Merge any number of KV partitions, then call `finish` exactly once.
#[derive(Clone, Debug)]
pub struct AttentionPartial {
    max: f64,
    sum: f64,
    weighted: Vec<f64>,
}

impl AttentionPartial {
    pub fn new(value_dim: usize) -> Result<Self, EngError> {
        if value_dim == 0 {
            return Err(EngError::BadRequest(
                "attention value dimension must be positive".into(),
            ));
        }
        Ok(Self {
            max: f64::NEG_INFINITY,
            sum: 0.0,
            weighted: vec![0.0; value_dim],
        })
    }

    /// `score` is an already-scaled QK logit. Omit masked keys entirely.
    pub fn push(&mut self, score: f64, value: &[f64]) -> Result<(), EngError> {
        if value.len() != self.weighted.len()
            || !score.is_finite()
            || value.iter().any(|v| !v.is_finite())
        {
            return Err(EngError::BadRequest(
                "attention score/value must be finite and match the value dimension".into(),
            ));
        }
        let max = self.max.max(score);
        let old = (self.max - max).exp();
        let new = (score - max).exp();
        self.sum = self.sum * old + new;
        for (out, &v) in self.weighted.iter_mut().zip(value) {
            *out = *out * old + new * v;
        }
        self.max = max;
        Ok(())
    }

    pub fn merge(&mut self, other: &Self) -> Result<(), EngError> {
        if self.weighted.len() != other.weighted.len() {
            return Err(EngError::BadRequest(
                "attention partition value dimensions differ".into(),
            ));
        }
        if other.sum == 0.0 {
            return Ok(());
        }
        if self.sum == 0.0 {
            *self = other.clone();
            return Ok(());
        }
        let max = self.max.max(other.max);
        let a = (self.max - max).exp();
        let b = (other.max - max).exp();
        self.sum = self.sum * a + other.sum * b;
        for (out, &v) in self.weighted.iter_mut().zip(&other.weighted) {
            *out = *out * a + v * b;
        }
        self.max = max;
        Ok(())
    }

    /// Adds the sink once, after merging all KV partitions. An empty real-key set returns zero,
    /// including with all keys masked.
    pub fn finish(self, sink_logit: f64) -> Result<Vec<f64>, EngError> {
        if !sink_logit.is_finite() {
            return Err(EngError::BadRequest(
                "attention sink logit must be finite".into(),
            ));
        }
        let max = self.max.max(sink_logit);
        let rescale = (self.max - max).exp();
        let denominator = self.sum * rescale + (sink_logit - max).exp();
        let output: Vec<_> = self
            .weighted
            .into_iter()
            .map(|v| v * rescale / denominator)
            .collect();
        if output.iter().any(|x| !x.is_finite()) {
            return Err(EngError::BadRequest(
                "attention value accumulation overflowed".into(),
            ));
        }
        Ok(output)
    }
}

/// The relative-position bias of one query head: `sum_j table[j][distance] * relative[j]`
/// for a key `distance` positions behind the query, 0 from `extent` on.
#[derive(Clone, Copy)]
pub(crate) struct Bias<'a> {
    /// `[d_rel][extent]`: one table row per coefficient.
    pub table: &'a [f32],
    pub extent: usize,
    /// `[d_rel]`: this head's coefficients.
    pub relative: &'a [f32],
}

impl Bias<'_> {
    fn at(&self, distance: u64) -> f64 {
        if distance >= self.extent as u64 {
            return 0.0;
        }
        let d = distance as usize;
        self.table
            .chunks_exact(self.extent)
            .zip(self.relative)
            .map(|(row, c)| f64::from(row[d]) * f64::from(*c))
            .sum()
    }
}

/// The query side of one attention call.
pub(crate) struct Query<'a> {
    pub vector: &'a [f32],
    /// Multiplies every QK product. The bias is added after it, as in the exact reference.
    pub scale: f64,
    pub bias: Bias<'a>,
    /// The query's own position: row `at` lies `position - at` behind it.
    pub position: u64,
}

/// The rows one query attends to.
pub(crate) struct Partitions<'a, E> {
    /// Fitted pages: the key page and the value page of one (visit, KV head, row range).
    /// The pairs cover disjoint row ranges, and no page overlaps the tail.
    pub pages: &'a [(&'a DerivedPage, &'a DerivedPage)],
    /// Precise rows, exact wherever they are placed. They are sorted and hold no repeats.
    pub resident: &'a [u64],
    /// The recent tail, exact.
    pub tail: Range<u64>,
    /// The exact key and value row of one position, `width` floats each.
    pub exact: E,
}

fn bad(what: &str) -> EngError {
    EngError::BadRequest(format!("derived attention: {what}"))
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

/// The query in a key table's transform basis: `w[c] = sum_i inv[c][i] * q[i]`.
fn transform(t: &Table, query: &[f32]) -> Vec<f64> {
    let n = t.n;
    (0..n)
        .map(|c| {
            (0..n)
                .map(|i| f64::from(t.inv[c * n + i]) * f64::from(query[i]))
                .sum()
        })
        .collect()
}

/// `q · x` for a key row that decodes to `mu + sum_c ((code + 0.5) * step[c]) * inv[c]`.
fn code_score(t: &Table, w: &[f64], query: &[f32], codes: &[i8]) -> f64 {
    let mut score = dot(query, &t.mu);
    for c in 0..t.n {
        if t.bits[c] != 0 {
            score += (f64::from(codes[c]) + 0.5) * f64::from(t.step[c]) * w[c];
        }
    }
    score
}

/// Codes of one packed row in codec order. A value row also yields its gain.
fn unpack_row(
    page: &DerivedPage,
    row: usize,
    codes: &mut [i8],
    gain: &mut [f32],
) -> Result<(), EngError> {
    let words = page.row_words();
    let packed = page
        .packed_rows()
        .get(row * words..row * words + words)
        .ok_or_else(|| bad("a page holds fewer rows than its key names"))?;
    kvq_codec::unpack_rows(page.table(), packed, codes, gain);
    Ok(())
}

/// The exclusive end of the rows a page pair covers, after checking that it is one pair.
fn page_pair_ends(key: &DerivedPage, value: &DerivedPage, width: usize) -> Result<u64, EngError> {
    let (ki, vi) = (key.inputs(), value.inputs());
    if ki.key.plane != Plane::Key
        || vi.key.plane != Plane::Value
        || ki.row_width != width
        || vi.row_width != width
    {
        return Err(bad(
            "a page pair is a key page and a value page of the query width",
        ));
    }
    if (ki.key.visit, ki.key.kv_head, ki.key.first_row, ki.key.rows)
        != (vi.key.visit, vi.key.kv_head, vi.key.first_row, vi.key.rows)
    {
        return Err(bad(
            "the pages of a pair cover one visit, KV head and row range",
        ));
    }
    Ok(ki.key.first_row + ki.key.rows as u64)
}

/// The score the device kernel forms for one key row from the int8 table and `aux` of
/// [`DerivedPage::table_words`] alone. The `aux` slice holds `step * scale`, `mu` and `bits`.
/// Values in `codes` are in codec order. The kernel reads a packed row, whose codes follow
/// `pack_perm`, which the caller takes once per page.
fn kernel_score(
    page: &DerivedPage,
    query: &[f32],
    codes: &[i8],
    perm: &[usize],
) -> Result<f64, EngError> {
    let (inv8, aux) = page.table_words();
    let n = query.len();
    if page.inputs().key.plane != Plane::Key
        || page.inputs().row_width != n
        || codes.len() != n
        || aux.len() != 3 * n
        || perm.len() != n
    {
        return Err(bad("kernel_score takes a key page of the query width"));
    }
    // Kernel component `c` is codec component `perm[c]`; a key table keeps its coefficient
    // (component, dimension `i`) at `i * n + c`.
    let mut score = dot(query, &aux[n..2 * n]);
    for (c, &component) in perm.iter().enumerate() {
        let (step, bits) = (&aux[c], &aux[2 * n + c]);
        if *bits != 0.0 {
            let w: f64 = (0..n)
                .map(|i| f64::from(inv8[i * n + c]) * f64::from(query[i]))
                .sum();
            score += (f64::from(codes[component]) + 0.5) * f64::from(*step) * w;
        }
    }
    Ok(score)
}

/// One fitted page pair into `out`: keys scored in the compressed domain, values decoded.
/// A row of the resident set is left to the precise partition.
fn coarse_page(
    out: &mut AttentionPartial,
    key: &DerivedPage,
    value: &DerivedPage,
    query: &Query<'_>,
    resident: &[u64],
    kernel_table: bool,
) -> Result<(), EngError> {
    let first = key.inputs().key.first_row;
    let (t, vector) = (key.table(), query.vector);
    // the kernel's table needs no query-side transform, but its packed-row order
    let (w, perm) = if kernel_table {
        (Vec::new(), pack_perm(t))
    } else {
        (transform(t, vector), Vec::new())
    };
    let (mut codes, mut gain, mut value_row) = (
        vec![0i8; vector.len()],
        vec![0.0f32; 1],
        vec![0.0f32; vector.len()],
    );
    for r in 0..key.inputs().key.rows {
        let at = first + r as u64;
        if resident.binary_search(&at).is_ok() {
            continue;
        }
        unpack_row(key, r, &mut codes, &mut [])?;
        let score = if kernel_table {
            kernel_score(key, vector, &codes, &perm)?
        } else {
            code_score(t, &w, vector, &codes)
        };
        unpack_row(value, r, &mut codes, &mut gain)?;
        kvq_codec::decode(value.table(), &codes, &gain, &mut value_row);
        let value: Vec<f64> = value_row.iter().map(|v| f64::from(*v)).collect();
        out.push(
            query.scale * score + query.bias.at(query.position - at),
            &value,
        )?;
    }
    Ok(())
}

/// Attention of `query` over `partitions`: `query.vector.len()` values, the sink in the softmax.
pub(crate) fn attend<E>(
    query: &Query<'_>,
    sink: f64,
    partitions: Partitions<'_, E>,
) -> Result<Vec<f64>, EngError>
where
    E: Fn(u64) -> Result<(Vec<f32>, Vec<f32>), EngError>,
{
    attend_scored(query, sink, partitions, false)
}

/// [`attend`] with the fitted pages scored as the device kernel forms them, through the int8
/// table ([`kernel_score`]).
pub(crate) fn attend_kernel<E>(
    query: &Query<'_>,
    sink: f64,
    partitions: Partitions<'_, E>,
) -> Result<Vec<f64>, EngError>
where
    E: Fn(u64) -> Result<(Vec<f32>, Vec<f32>), EngError>,
{
    attend_scored(query, sink, partitions, true)
}

fn attend_scored<E>(
    query: &Query<'_>,
    sink: f64,
    partitions: Partitions<'_, E>,
    kernel_table: bool,
) -> Result<Vec<f64>, EngError>
where
    E: Fn(u64) -> Result<(Vec<f32>, Vec<f32>), EngError>,
{
    let width = query.vector.len();
    if partitions.resident.windows(2).any(|w| w[0] >= w[1]) {
        return Err(bad("the resident rows are sorted, without repeats"));
    }
    let (mut coarse, mut precise) = (AttentionPartial::new(width)?, AttentionPartial::new(width)?);
    for &(key, value) in partitions.pages {
        let end = page_pair_ends(key, value, width)?;
        if end > query.position + 1 {
            return Err(bad("a fitted page reaches ahead of the query"));
        }
        if partitions.tail.start < end {
            return Err(bad("a fitted page overlaps the recent tail"));
        }
        coarse_page(
            &mut coarse,
            key,
            value,
            query,
            partitions.resident,
            kernel_table,
        )?;
    }
    let push_exact = |part: &mut AttentionPartial, at: u64| -> Result<(), EngError> {
        let (key, value) = (partitions.exact)(at)?;
        if key.len() != width || value.len() != width {
            return Err(bad("an exact row does not match the query width"));
        }
        let distance = query
            .position
            .checked_sub(at)
            .ok_or_else(|| bad("an exact row lies ahead of the query"))?;
        let value: Vec<f64> = value.iter().map(|v| f64::from(*v)).collect();
        part.push(
            query.scale * dot(query.vector, &key) + query.bias.at(distance),
            &value,
        )
    };
    for &at in partitions.resident {
        push_exact(&mut precise, at)?;
    }
    for at in partitions.tail.clone() {
        if partitions.resident.binary_search(&at).is_err() {
            push_exact(&mut precise, at)?;
        }
    }
    precise.merge(&coarse)?;
    precise.finish(sink)
}
