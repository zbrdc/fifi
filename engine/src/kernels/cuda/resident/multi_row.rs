//! Runs many rows in one launch for DeltaNet conv, DeltaNet recurrence, attention preparation, KV8
//! append, and KV8 decode attention. Each of the `n` rows is the single token of its own sequence.
//! The decode window of several sequences runs these entries once per layer instead of once per
//! sequence per layer.
//!
//! Row `r` of a launch reads row `r` of every per-row input (`proj`, `conv`, `q`, ... laid out as
//! `n` rows of the single-token shape) and writes row `r` of every per-row output. What differs
//! per row lives in a device table that this module builds from proved ranges:
//!
//! - [`StateRows`]: `n` recurrent or conv state ranges of one layer, one per row.
//! - [`KvRows`]: `n` records, one per row's sequence. Each holds the KV8 planes of one layer
//!   and that sequence's 32-byte `StepParams` block. Its offsets are position at byte 4, `kv_len`
//!   at byte 8, and status at byte 16. The kernels read the words at run time, so one captured
//!   graph serves every position of every row.
//!
//! A table is built once per window composition and layer because sequence state addresses do not
//! move. It holds its ranges by lifetime, so it cannot outlive the buffers it names. Building a
//! table proves each range fits its geometry and is aligned. It also proves kernel-written ranges
//! do not overlap each other. A call proves them apart from its own outputs.
//!
//! Each entry computes row `r` as the single-token entry computes it for that row alone. One launch
//! of `n` rows produces the bytes of `n` single-row launches (compared bit for bit by device
//! tests). An out-of-range position or `kv_len` refuses only that row, as in the single-token
//! launch. Its `q` or `out` row becomes NaN, none of its plane bytes change, and mask 4 reaches its
//! status word. Every refusal of a malformed call is a `BadRequest` before any native call.

#![cfg_attr(
    not(test),
    expect(dead_code, reason = "staged for the many-rows decode window")
)]

use crate::EngError;
use crate::kernels::cuda::context::{Claim, require_apart, require_fit};
use crate::kernels::cuda::native::resident::multi_row::{
    Append16MultiRaw, AppendMultiRaw, ConvMultiRaw, DecodeMultiRaw, DeltaMultiRaw, GemmaMultiRaw,
    KV_ROW_BYTES, KvRowRaw, MULTI_ROW_MAX, PrepMultiRaw, STATE_ENTRY_BYTES, STEP_BYTES,
    attn_decode_gemma_multi_launch, attn_decode_gemma_multi_launch_q8, attn_decode_multi_launch,
    attn_decode_q8_multi_hadamard_launch, attn_decode_q8_multi_launch,
    attn_decode_q8_multi_short_launch, attn_prep_multi_launch, gdn_conv_multi_launch,
    gdn_delta_multi_launch, kv8_append_multi_hadamard_launch, kv8_append_multi_launch,
    kv16_append_multi_launch,
};
use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
use crate::kernels::cuda::resident::attn_decode_gemma::{AttnDecodeGemmaSplit, admit_gemma_heads};
use crate::kernels::cuda::resident::attn_decode_q8::{
    AttnQ8Shape, GROUP, attn_q8_part_bytes, attn_q8_part_bytes_for,
};
use crate::kernels::cuda::resident::attn_prep::{HEAD_DIM, RopeParams, check_rope};
use crate::kernels::cuda::resident::gdn_conv::ConvShape;
use crate::kernels::cuda::resident::gdn_delta::{
    DeltaShape, DeltaWeights, GDN_EPS, check_counts, check_rows, delta_bytes,
};
use crate::kernels::cuda::resident::kv8_append::{GROUP as QUANT_GROUP, Kv8CodeScale, Kv8Shape};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

/// Bytes of one row record of a KV table, one pointer entry of a state table, and of the step block a row names.
pub(crate) const ROW_RECORD_BYTES: usize = KV_ROW_BYTES;
pub(crate) const STATE_TABLE_ENTRY_BYTES: usize = STATE_ENTRY_BYTES;
pub(crate) const STEP_BLOCK_BYTES: usize = STEP_BYTES;

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("multi_row: {tag}: {detail}"))
}

fn check_rows_count(n: usize) -> Result<(), EngError> {
    if (1..=MULTI_ROW_MAX).contains(&n) {
        Ok(())
    } else {
        Err(rule(
            "rows",
            &format!("a launch takes 1 to {MULTI_ROW_MAX} rows, got {n}"),
        ))
    }
}

/// Where the pointers of a [`StateRows`] sit on the device. Either a dedicated buffer, or a range
/// of a buffer the caller keeps and rewrites per step.
enum StateTable<'b> {
    Owned(DeviceBuffer),
    Placed(DeviceRange<'b>),
}

/// The addresses of `n` state ranges of one layer, one per row, in a device table.
pub(crate) struct StateRows<'b> {
    table: StateTable<'b>,
    ranges: Vec<DeviceRange<'b>>,
}

impl<'b> StateRows<'b> {
    /// Rows in the table.
    pub(crate) fn len(&self) -> usize {
        self.ranges.len()
    }

    /// The `n` state pointers as a device range.
    fn range(&self) -> Result<DeviceRange<'_>, EngError> {
        match &self.table {
            StateTable::Owned(buffer) => buffer.range(0, self.ranges.len() * STATE_ENTRY_BYTES),
            StateTable::Placed(range) => Ok(*range),
        }
    }
}

/// The KV8 planes of one layer and the step block of one row's sequence (see the module doc).
#[derive(Clone, Copy)]
pub(crate) struct KvRow<'b> {
    pub(crate) k_codes: DeviceRange<'b>,
    pub(crate) k_scales: DeviceRange<'b>,
    pub(crate) v_codes: DeviceRange<'b>,
    pub(crate) v_scales: DeviceRange<'b>,
    pub(crate) step: DeviceRange<'b>,
    /// Plane cells per head of this row's planes. Rows of one launch may differ (a pooled session
    /// holds the cells its request was sized to). Every entry reads the row's own count for bounds
    /// and plane strides. A call's `cells` field is not read.
    pub(crate) cells: usize,
}

/// Where the records of a [`KvRows`] sit on the device. Either a dedicated buffer, or a range of a
/// buffer the caller keeps and rewrites per step.
enum KvTable<'b> {
    Owned(DeviceBuffer),
    Placed(DeviceRange<'b>),
}

/// The records of `n` rows in a device table.
pub(crate) struct KvRows<'b> {
    table: KvTable<'b>,
    rows: Vec<KvRow<'b>>,
}

impl KvRows<'_> {
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    /// The fewest cells of any row.
    fn min_cells(&self) -> usize {
        self.rows.iter().map(|row| row.cells).min().unwrap_or(0)
    }

    /// The `n` records as a device range.
    fn range(&self) -> Result<DeviceRange<'_>, EngError> {
        match &self.table {
            KvTable::Owned(buffer) => buffer.range(0, self.rows.len() * KV_ROW_BYTES),
            KvTable::Placed(range) => Ok(*range),
        }
    }
}

/// Reusable host shadow for [`CudaContext::state_rows_layers_cached`]
/// and [`CudaContext::kv_rows_layers_cached`]. Skips per-step `O(m^2)` disjointness re-checks
/// and H2D uploads for matching uploads. A match requires identical target table buffer, stream,
/// serialized addresses, range lengths, and per-layer spans.
///
/// The caller keeps exclusive ownership of the paired `table: &DeviceBuffer` (nothing else may
/// write into it between calls). Any validation or enqueue error clears the shadow.
#[derive(Default)]
pub(crate) struct LayerTableCache {
    stream_id: u64,
    table_addr: u64,
    table_bytes: usize,
    prev_bytes: Vec<u8>,
    cur_bytes: Vec<u8>,
    prev_lens: Vec<usize>,
    cur_lens: Vec<usize>,
    prev_spans: Vec<(usize, usize)>,
    spans: Vec<(usize, usize)>,
}

impl LayerTableCache {
    fn clear(&mut self) {
        self.stream_id = 0;
        self.table_addr = 0;
        self.table_bytes = 0;
        self.prev_bytes.clear();
        self.prev_lens.clear();
        self.prev_spans.clear();
        self.spans.clear();
    }

    fn begin(&mut self) {
        self.cur_bytes.clear();
        self.cur_lens.clear();
        self.spans.clear();
    }

    fn is_hit(&self, stream_id: u64, table_addr: u64, table_bytes: usize) -> bool {
        !self.prev_bytes.is_empty()
            && self.stream_id == stream_id
            && self.table_addr == table_addr
            && self.table_bytes == table_bytes
            && self.cur_bytes == self.prev_bytes
            && self.cur_lens == self.prev_lens
            && self.spans == self.prev_spans
    }

    fn commit(&mut self, stream_id: u64, table_addr: u64, table_bytes: usize) {
        self.stream_id = stream_id;
        self.table_addr = table_addr;
        self.table_bytes = table_bytes;
        std::mem::swap(&mut self.prev_bytes, &mut self.cur_bytes);
        std::mem::swap(&mut self.prev_lens, &mut self.cur_lens);
        self.prev_spans.clone_from(&self.spans);
    }
}

impl CudaContext {
    /// Writes the table of `ranges`, one state range per row. Refused as `BadRequest` for no rows
    /// or more than 256. Also refused for unaligned ranges (not 4-byte aligned) or ranges from
    /// another context. Two ranges sharing a byte are also refused (rows write their own state).
    pub(crate) fn state_rows<'b>(
        &self,
        ranges: &[DeviceRange<'b>],
    ) -> Result<StateRows<'b>, EngError> {
        let bytes = self.state_table_bytes(ranges)?;
        Ok(StateRows {
            table: StateTable::Owned(self.upload(&bytes)?),
            ranges: ranges.to_vec(),
        })
    }

    /// Writes state pointer tables of several layers into `table`, one after another from byte 0.
    /// Reuses `cache` to skip per-layer `Vec` allocations, `O(m^2)` disjointness re-checks, and H2D
    /// DMA upload on matching uploads. A match requires identical table contents, range lengths,
    /// per-layer spans, buffer address, and stream.
    pub(crate) fn state_rows_layers_cached<'b>(
        &self,
        stream: &DeviceStream,
        table: &'b DeviceBuffer,
        cache: &mut LayerTableCache,
        layers: &[Vec<DeviceRange<'b>>],
    ) -> Result<Vec<StateRows<'b>>, EngError> {
        let res = (|| -> Result<Vec<StateRows<'b>>, EngError> {
            cache.begin();
            for ranges in layers {
                let at = cache.cur_bytes.len();
                check_rows_count(ranges.len())?;
                for range in ranges {
                    require_fit("state", range, 4, 4)?;
                    let addr = self.raw_range(range)?.address().addr() as u64;
                    cache.cur_bytes.extend_from_slice(&addr.to_le_bytes());
                    cache.cur_lens.push(range.bytes());
                }
                cache.spans.push((at, ranges.len() * STATE_ENTRY_BYTES));
            }
            if cache.cur_bytes.is_empty() {
                return Ok(Vec::new());
            }
            let stream_id = stream.id();
            let table_full = table.range(0, table.bytes())?;
            let table_addr = self.raw_range(&table_full)?.address().addr() as u64;
            let table_bytes = table.bytes();
            if !cache.is_hit(stream_id, table_addr, table_bytes) {
                for ranges in layers {
                    check_state_ranges_apart(ranges)?;
                }
                table.write_at_enqueue(stream, 0, &cache.cur_bytes)?;
                cache.commit(stream_id, table_addr, table_bytes);
            }
            layers
                .iter()
                .zip(cache.spans.iter().copied())
                .map(|(ranges, (at, len))| {
                    Ok(StateRows {
                        table: StateTable::Placed(table.range(at, len)?),
                        ranges: ranges.clone(),
                    })
                })
                .collect()
        })();
        if res.is_err() {
            cache.clear();
        }
        res
    }

    fn state_table_bytes(&self, ranges: &[DeviceRange<'_>]) -> Result<Vec<u8>, EngError> {
        check_rows_count(ranges.len())?;
        let mut bytes = Vec::with_capacity(ranges.len() * STATE_ENTRY_BYTES);
        for range in ranges {
            require_fit("state", range, 4, 4)?;
            bytes
                .extend_from_slice(&(self.raw_range(range)?.address().addr() as u64).to_le_bytes());
        }
        check_state_ranges_apart(ranges)?;
        Ok(bytes)
    }

    /// Writes the table of `rows`, one KV record per row. Refused as `BadRequest` for no rows, more
    /// than 256, or a step block under 32 bytes. Also refused for a plane that is not 4-byte
    /// aligned or belongs to another context.
    pub(crate) fn kv_rows<'b>(&self, rows: &[KvRow<'b>]) -> Result<KvRows<'b>, EngError> {
        let bytes = self.kv_table_bytes(rows)?;
        Ok(KvRows {
            table: KvTable::Owned(self.upload(&bytes)?),
            rows: rows.to_vec(),
        })
    }

    /// Writes the tables of several layers into `table`, one after another from byte 0, in one
    /// stream-ordered copy. Returns one [`KvRows`] per layer. A caller that steps every token keeps
    /// `table` and calls this once per step, avoiding allocation or synchronization. `table` must
    /// hold `64 * (the rows of all layers)` bytes at 8-byte alignment. Every layer is checked
    /// as [`Self::kv_rows`] does.
    pub(crate) fn kv_rows_layers<'b>(
        &self,
        stream: &DeviceStream,
        table: &'b DeviceBuffer,
        layers: &[Vec<KvRow<'b>>],
    ) -> Result<Vec<KvRows<'b>>, EngError> {
        let mut scratch = LayerTableCache::default();
        self.kv_rows_layers_cached(stream, table, &mut scratch, layers)
    }

    /// Like [`Self::kv_rows_layers`], reusing `cache` to skip per-layer `Vec` allocations, `O(m^2)`
    /// disjointness re-checks, and H2D DMA upload on matching uploads. A match requires identical
    /// table contents, range lengths, buffer address, and stream.
    pub(crate) fn kv_rows_layers_cached<'b>(
        &self,
        stream: &DeviceStream,
        table: &'b DeviceBuffer,
        cache: &mut LayerTableCache,
        layers: &[Vec<KvRow<'b>>],
    ) -> Result<Vec<KvRows<'b>>, EngError> {
        let res = (|| -> Result<Vec<KvRows<'b>>, EngError> {
            cache.begin();
            for rows in layers {
                let at = cache.cur_bytes.len();
                self.append_kv_table_bytes(rows, &mut cache.cur_bytes, Some(&mut cache.cur_lens))?;
                cache.spans.push((at, rows.len() * KV_ROW_BYTES));
            }
            if cache.cur_bytes.is_empty() {
                return Err(rule("rows", "no layer has a row"));
            }
            let stream_id = stream.id();
            let table_full = table.range(0, table.bytes())?;
            let table_addr = self.raw_range(&table_full)?.address().addr() as u64;
            let table_bytes = table.bytes();
            if !cache.is_hit(stream_id, table_addr, table_bytes) {
                for rows in layers {
                    check_kv_rows_apart(rows)?;
                }
                table.write_at_enqueue(stream, 0, &cache.cur_bytes)?;
                cache.commit(stream_id, table_addr, table_bytes);
            }
            layers
                .iter()
                .zip(cache.spans.iter().copied())
                .map(|(rows, (at, len))| {
                    Ok(KvRows {
                        table: KvTable::Placed(table.range(at, len)?),
                        rows: rows.clone(),
                    })
                })
                .collect()
        })();
        if res.is_err() {
            cache.clear();
        }
        res
    }

    /// The device image of the records of `rows`, after every check of [`Self::kv_rows`].
    fn kv_table_bytes(&self, rows: &[KvRow<'_>]) -> Result<Vec<u8>, EngError> {
        let mut bytes = Vec::with_capacity(rows.len() * KV_ROW_BYTES);
        self.append_kv_table_bytes(rows, &mut bytes, None)?;
        check_kv_rows_apart(rows)?;
        Ok(bytes)
    }

    fn append_kv_table_bytes(
        &self,
        rows: &[KvRow<'_>],
        bytes: &mut Vec<u8>,
        mut lens: Option<&mut Vec<usize>>,
    ) -> Result<(), EngError> {
        check_rows_count(rows.len())?;
        for row in rows {
            let addr = |range: &DeviceRange<'_>, align: usize, name: &str| {
                if !range.offset().is_multiple_of(align) {
                    return Err(rule(
                        name,
                        &format!("the range is not {align}-byte aligned"),
                    ));
                }
                Ok(self.raw_range(range)?.address().addr() as u64)
            };
            require_fit("step", &row.step, STEP_BYTES, 4)?;
            let raw = KvRowRaw {
                k_codes: addr(&row.k_codes, 4, "k_codes")?,
                k_scales: addr(&row.k_scales, 4, "k_scales")?,
                v_codes: addr(&row.v_codes, 4, "v_codes")?,
                v_scales: addr(&row.v_scales, 4, "v_scales")?,
                step: addr(&row.step, 4, "step")?,
                cells: u64::try_from(row.cells)
                    .map_err(|_| rule("cells", "the row's cell count overflows"))?,
                reserved: [0; 2],
            };
            for word in [
                raw.k_codes,
                raw.k_scales,
                raw.v_codes,
                raw.v_scales,
                raw.step,
                raw.cells,
            ]
            .into_iter()
            .chain(raw.reserved)
            {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            if let Some(lens) = lens.as_deref_mut() {
                lens.extend_from_slice(&[
                    row.k_codes.bytes(),
                    row.k_scales.bytes(),
                    row.v_codes.bytes(),
                    row.v_scales.bytes(),
                    row.step.bytes(),
                ]);
            }
        }
        Ok(())
    }
}

fn check_state_ranges_apart(ranges: &[DeviceRange<'_>]) -> Result<(), EngError> {
    let claims: Vec<Claim<'_>> = ranges
        .iter()
        .map(|range| Claim::of("state", range, range.bytes()))
        .collect();
    for (i, claim) in claims.iter().enumerate() {
        for other in &claims[i + 1..] {
            require_apart(claim, other)?;
        }
    }
    Ok(())
}

// Two rows never share a step block (its status word is written by each), and no step block
// shares a byte with any plane named by the table.
fn check_kv_rows_apart(rows: &[KvRow<'_>]) -> Result<(), EngError> {
    let steps: Vec<Claim<'_>> = rows
        .iter()
        .map(|row| Claim::of("step", &row.step, STEP_BYTES))
        .collect();
    for (i, step) in steps.iter().enumerate() {
        for other in &steps[i + 1..] {
            require_apart(step, other)?;
        }
        for row in rows {
            for (name, plane) in [
                ("k_codes", &row.k_codes),
                ("k_scales", &row.k_scales),
                ("v_codes", &row.v_codes),
                ("v_scales", &row.v_scales),
            ] {
                require_apart(step, &Claim::of(name, plane, plane.bytes()))?;
            }
        }
    }
    Ok(())
}

/// The geometry the planes of every row of a call must hold, and the check that they do.
fn check_planes(rows: &KvRows<'_>, shape: &Kv8Shape, write: bool) -> Result<(), EngError> {
    // Each row's planes hold its own cells; `shape.cells` is not read.
    let own = |row: &KvRow<'_>| Kv8Shape {
        cells: row.cells,
        ..*shape
    };
    for row in &rows.rows {
        let sized = own(row);
        require_fit("k_codes", &row.k_codes, sized.code_bytes(), 4)?;
        require_fit("v_codes", &row.v_codes, sized.code_bytes(), 4)?;
        require_fit("k_scales", &row.k_scales, sized.scale_bytes(), 4)?;
        require_fit("v_scales", &row.v_scales, sized.scale_bytes(), 4)?;
    }
    if !write {
        return Ok(());
    }
    // Rows append to their own planes: no plane byte of one row is a plane byte of another row,
    // or of the same row's other plane.
    let mut claims = Vec::with_capacity(rows.rows.len() * 4);
    for row in &rows.rows {
        let sized = own(row);
        claims.push(Claim::of("k_codes", &row.k_codes, sized.code_bytes()));
        claims.push(Claim::of("v_codes", &row.v_codes, sized.code_bytes()));
        claims.push(Claim::of("k_scales", &row.k_scales, sized.scale_bytes()));
        claims.push(Claim::of("v_scales", &row.v_scales, sized.scale_bytes()));
    }
    for (i, claim) in claims.iter().enumerate() {
        for other in &claims[i + 1..] {
            require_apart(claim, other)?;
        }
    }
    Ok(())
}

/// `range` (`bytes` of it) shares no byte with any row's step block. With `planes` giving
/// `(codes, scales)` byte counts per row, it shares no byte with any row's planes either.
fn apart_from_rows(
    rows: &KvRows<'_>,
    name: &'static str,
    range: &DeviceRange<'_>,
    bytes: usize,
    planes: Option<(usize, usize)>,
) -> Result<(), EngError> {
    let claim = Claim::of(name, range, bytes);
    for row in &rows.rows {
        require_apart(&claim, &Claim::of("step", &row.step, STEP_BYTES))?;
        if let Some((codes, scales)) = planes {
            require_apart(&claim, &Claim::of("k_codes", &row.k_codes, codes))?;
            require_apart(&claim, &Claim::of("v_codes", &row.v_codes, codes))?;
            require_apart(&claim, &Claim::of("k_scales", &row.k_scales, scales))?;
            require_apart(&claim, &Claim::of("v_scales", &row.v_scales, scales))?;
        }
    }
    Ok(())
}

/// `range` (`bytes` of it) shares no byte with the `KV_ROW_BYTES` device table itself.
fn apart_from_table(
    rows: &KvRows<'_>,
    name: &'static str,
    range: &DeviceRange<'_>,
    bytes: usize,
) -> Result<(), EngError> {
    let table = rows.range()?;
    require_apart(
        &Claim::of(name, range, bytes),
        &Claim::of("rows", &table, rows.len() * KV_ROW_BYTES),
    )
}

/// As [`apart_from_rows`] with the plane sizes given per cell `(codes, scales)`: each row's planes
/// hold its own cells.
fn apart_from_rows_per_cell(
    rows: &KvRows<'_>,
    name: &'static str,
    range: &DeviceRange<'_>,
    bytes: usize,
    per_cell: (usize, usize),
) -> Result<(), EngError> {
    let claim = Claim::of(name, range, bytes);
    for row in &rows.rows {
        let (codes, scales) = (per_cell.0 * row.cells, per_cell.1 * row.cells);
        require_apart(&claim, &Claim::of("step", &row.step, STEP_BYTES))?;
        require_apart(&claim, &Claim::of("k_codes", &row.k_codes, codes))?;
        require_apart(&claim, &Claim::of("v_codes", &row.v_codes, codes))?;
        if scales > 0 {
            require_apart(&claim, &Claim::of("k_scales", &row.k_scales, scales))?;
            require_apart(&claim, &Claim::of("v_scales", &row.v_scales, scales))?;
        }
    }
    Ok(())
}

/// The conv of `states.len()` rows. `shape.m` is the row count and must equal it.
pub(crate) struct ConvMultiCall<'b> {
    pub(crate) shape: ConvShape,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) weights: DeviceRange<'b>,
    pub(crate) states: &'b StateRows<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// The delta recurrence of `states.len()` rows. `shape.m` is the row count and must equal it.
pub(crate) struct DeltaMultiCall<'b> {
    pub(crate) shape: DeltaShape,
    pub(crate) eps: f32,
    pub(crate) conv: DeviceRange<'b>,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) weights: DeltaWeights<'b>,
    pub(crate) states: &'b StateRows<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// The attention preparation of `rows.len()` rows (the f32 rows instance): `q` is f32
/// `[n][n_head][256]`, `k_rows` and `v_rows` f32 `[n][n_kv_head][256]`, all 16-byte aligned.
/// Linear calls (`ring == 0`) bound each row's position word by `row.cells`. Ring calls
/// (`ring > 0`) bound it by `kMaxCells`.
pub(crate) struct PrepMultiCall<'b> {
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) n_rot: usize,
    pub(crate) ld: usize,
    pub(crate) rope: RopeParams,
    pub(crate) proj: DeviceRange<'b>,
    /// The per-head RMSNorm weights of the query and key heads, f32 `head_dim` each, or `None`
    /// for a layer whose heads are not normalized.
    pub(crate) norms: Option<(DeviceRange<'b>, DeviceRange<'b>)>,
    pub(crate) k_rows: DeviceRange<'b>,
    pub(crate) v_rows: DeviceRange<'b>,
    pub(crate) q: DeviceRange<'b>,
    /// Sliding-window ring size (`0` for linear `[0, row.cells)` bounds, `1..=min_cells` for
    /// ring bounds `[0, kMaxCells)`).
    pub(crate) ring: usize,
    pub(crate) rows: &'b KvRows<'b>,
    pub(crate) inv_freq: Option<DeviceRange<'b>>,
}

/// The KV8 append of `rows.len()` rows: `k` and `v` are f32 `[n][n_kv_head][head_dim]`.
pub(crate) struct AppendMultiCall<'b> {
    pub(crate) shape: Kv8Shape,
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) rows: &'b KvRows<'b>,
}

/// The KV8 decode attention of `rows.len()` rows. `shape.m` is the row count and must equal it.
pub(crate) struct DecodeMultiCall<'b> {
    pub(crate) shape: AttnQ8Shape,
    pub(crate) span: AttnSpan,
    pub(crate) split: AttnSplit,
    pub(crate) scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    pub(crate) rows: &'b KvRows<'b>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// The Gemma decode attention (Bolt) of `rows.len()` rows: `q` and `out` are f32
/// `[n][n_q_head][head_dim]`, no output gate. `ring` as in the single-row call.
pub(crate) struct DecodeGemmaMultiCall<'b> {
    pub(crate) n_q_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) window: usize,
    pub(crate) ring: usize,
    pub(crate) scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) rows: &'b KvRows<'b>,
    pub(crate) split: Option<AttnDecodeGemmaSplit<'b>>,
    pub(crate) out: DeviceRange<'b>,
}

fn same_rows(what: &str, shape_rows: usize, table_rows: usize) -> Result<(), EngError> {
    if shape_rows == table_rows {
        Ok(())
    } else {
        Err(rule(
            "rows",
            &format!("{what}: the shape has {shape_rows} rows, the table {table_rows}"),
        ))
    }
}

/// Each state range is apart from every range in `others` (a state is written in place).
fn states_apart(states: &StateRows<'_>, need: usize, others: &[Claim<'_>]) -> Result<(), EngError> {
    for range in &states.ranges {
        require_fit("state", range, need, 4)?;
        let claim = Claim::of("state", range, need);
        for other in others {
            require_apart(&claim, other)?;
        }
    }
    Ok(())
}

impl CudaContext {
    /// One conv step for each row of `call.states`, on `stream`.
    pub(crate) fn gdn_conv_multi(
        &self,
        stream: &DeviceStream,
        call: ConvMultiCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let n = call.states.len();
        same_rows("conv", call.shape.m, n)?;
        let need = crate::kernels::cuda::resident::gdn_conv::conv_bytes(call.shape)?;
        if !(1..=65536).contains(&call.shape.channels)
            || !(call.shape.channels..=(1 << 20)).contains(&call.shape.ld)
        {
            return Err(rule("shape", "channels or ld is outside the conv limits"));
        }
        require_fit("proj", &call.proj, need.proj, 4)?;
        require_fit("weights", &call.weights, need.weights, 16)?;
        require_fit("out", &call.out, need.out, 4)?;
        let out = Claim::of("out", &call.out, need.out);
        require_apart(&out, &Claim::of("proj", &call.proj, need.proj))?;
        require_apart(&out, &Claim::of("weights", &call.weights, need.weights))?;
        let states_range = call.states.range()?;
        require_apart(
            &out,
            &Claim::of("states", &states_range, n * STATE_ENTRY_BYTES),
        )?;
        states_apart(
            call.states,
            3 * call.shape.channels * 4,
            &[
                out,
                Claim::of("proj", &call.proj, need.proj),
                Claim::of("weights", &call.weights, need.weights),
            ],
        )?;
        let raw = ConvMultiRaw {
            proj: self.raw_range(&call.proj)?,
            w: self.raw_range(&call.weights)?,
            states: self.raw_range(&call.states.range()?)?,
            out: self.raw_range(&call.out)?,
            n,
            ld: call.shape.ld,
            channels: call.shape.channels,
        };
        self.launch_on(stream, move |raw_stream| {
            gdn_conv_multi_launch(raw_stream, raw)
        })
    }

    /// One delta step for each row of `call.states`, on `stream`.
    pub(crate) fn gdn_delta_multi(
        &self,
        stream: &DeviceStream,
        call: DeltaMultiCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let n = call.states.len();
        same_rows("delta", call.shape.m, n)?;
        check_counts(&call.shape, call.eps)?;
        check_rows(&call.shape)?;
        let need = delta_bytes(call.shape)?;
        require_fit("conv", &call.conv, need.conv, 4)?;
        require_fit("proj", &call.proj, need.proj, 4)?;
        require_fit("a", &call.weights.a, need.a, 4)?;
        require_fit("dt_bias", &call.weights.dt_bias, need.dt_bias, 4)?;
        require_fit("norm_w", &call.weights.norm_w, need.norm_w, 4)?;
        require_fit("out", &call.out, need.out, 4)?;
        let out = Claim::of("out", &call.out, need.out);
        let reads = [
            Claim::of("conv", &call.conv, need.conv),
            Claim::of("proj", &call.proj, need.proj),
            Claim::of("a", &call.weights.a, need.a),
            Claim::of("dt_bias", &call.weights.dt_bias, need.dt_bias),
            Claim::of("norm_w", &call.weights.norm_w, need.norm_w),
        ];
        for read in &reads {
            require_apart(&out, read)?;
        }
        let states_range = call.states.range()?;
        require_apart(
            &out,
            &Claim::of("states", &states_range, n * STATE_ENTRY_BYTES),
        )?;
        let mut others = vec![out];
        others.extend(reads);
        states_apart(call.states, need.state, &others)?;
        let raw = DeltaMultiRaw {
            conv: self.raw_range(&call.conv)?,
            proj: self.raw_range(&call.proj)?,
            a: self.raw_range(&call.weights.a)?,
            dt_bias: self.raw_range(&call.weights.dt_bias)?,
            norm_w: self.raw_range(&call.weights.norm_w)?,
            states: self.raw_range(&call.states.range()?)?,
            out: self.raw_range(&call.out)?,
            n,
            conv_ld: call.shape.conv_ld,
            ld: call.shape.ld,
            offsets: [call.shape.z_off, call.shape.beta_off, call.shape.alpha_off],
            n_k_heads: call.shape.n_k_heads,
            n_v_heads: call.shape.n_v_heads,
            eps: GDN_EPS,
        };
        self.launch_on(stream, move |raw_stream| {
            gdn_delta_multi_launch(raw_stream, raw)
        })
    }

    /// The attention preparation of each row of `call.rows`, on `stream`.
    pub(crate) fn attn_prep_multi(
        &self,
        stream: &DeviceStream,
        call: PrepMultiCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let n = call.rows.len();
        check_rope(&call.rope)?;
        let d = call.head_dim;
        let heads_ok = (1..=256).contains(&call.n_head)
            && (1..=64).contains(&call.n_kv_head)
            && (d == 128 || d == HEAD_DIM);
        let rot_ok =
            call.n_rot == 0 || ((2..=d).contains(&call.n_rot) && call.n_rot.is_power_of_two());
        let row_w = (call.n_head * 2 + call.n_kv_head * 2) * d;
        let cells = call.rows.min_cells();
        if !(heads_ok
            && rot_ok
            && call.ld >= row_w
            && (1..(1 << 30)).contains(&cells)
            && call.ring <= cells)
        {
            return Err(rule(
                "shape",
                "heads, n_rot, ld, cells or ring are outside the limits",
            ));
        }
        let f = size_of::<f32>();
        require_fit("proj", &call.proj, ((n - 1) * call.ld + row_w) * f, 4)?;
        if let Some((q_norm, k_norm)) = &call.norms {
            require_fit("q_norm", q_norm, d * f, 4)?;
            require_fit("k_norm", k_norm, d * f, 4)?;
        }
        let q_bytes = n * call.n_head * d * f;
        let kv_bytes = n * call.n_kv_head * d * f;
        require_fit("q", &call.q, q_bytes, 16)?;
        require_fit("k_rows", &call.k_rows, kv_bytes, 16)?;
        require_fit("v_rows", &call.v_rows, kv_bytes, 16)?;
        let writes = [
            Claim::of("q", &call.q, q_bytes),
            Claim::of("k_rows", &call.k_rows, kv_bytes),
            Claim::of("v_rows", &call.v_rows, kv_bytes),
        ];
        let inv_freq_bytes = (call.n_rot / 2) * f;
        if let Some(inv_freq) = &call.inv_freq {
            require_fit("inv_freq", inv_freq, inv_freq_bytes, 4)?;
        }
        let mut reads = vec![Claim::of(
            "proj",
            &call.proj,
            ((n - 1) * call.ld + row_w) * f,
        )];
        if let Some((q_norm, k_norm)) = &call.norms {
            reads.push(Claim::of("q_norm", q_norm, d * f));
            reads.push(Claim::of("k_norm", k_norm, d * f));
        }
        if let Some(inv_freq) = &call.inv_freq {
            reads.push(Claim::of("inv_freq", inv_freq, inv_freq_bytes));
        }
        for (i, write) in writes.iter().enumerate() {
            for read in &reads {
                require_apart(write, read)?;
            }
            for other in &writes[i + 1..] {
                require_apart(write, other)?;
            }
        }
        let per_cell = (call.n_kv_head * d, call.n_kv_head * (d / QUANT_GROUP) * 2);
        for (name, range, bytes) in [
            ("q", &call.q, q_bytes),
            ("k_rows", &call.k_rows, kv_bytes),
            ("v_rows", &call.v_rows, kv_bytes),
        ] {
            apart_from_table(call.rows, name, range, bytes)?;
            apart_from_rows_per_cell(call.rows, name, range, bytes, per_cell)?;
        }
        apart_from_rows(
            call.rows,
            "proj",
            &call.proj,
            ((n - 1) * call.ld + row_w) * f,
            None,
        )?;
        if let Some((q_norm, k_norm)) = &call.norms {
            apart_from_rows(call.rows, "q_norm", q_norm, d * f, None)?;
            apart_from_rows(call.rows, "k_norm", k_norm, d * f, None)?;
        }
        if let Some(inv_freq) = &call.inv_freq {
            apart_from_rows(call.rows, "inv_freq", inv_freq, inv_freq_bytes, None)?;
        }
        let raw = PrepMultiRaw {
            proj: self.raw_range(&call.proj)?,
            norms: match &call.norms {
                Some((q_norm, k_norm)) => Some((self.raw_range(q_norm)?, self.raw_range(k_norm)?)),
                None => None,
            },
            k_rows: self.raw_range(&call.k_rows)?,
            v_rows: self.raw_range(&call.v_rows)?,
            q: self.raw_range(&call.q)?,
            table: self.raw_range(&call.rows.range()?)?,
            inv_freq: call
                .inv_freq
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            n,
            ld: call.ld,
            heads: [call.n_head, call.n_kv_head],
            head_dim: d,
            n_rot: call.n_rot,
            cells,
            ring: call.ring,
            eps: call.rope.eps,
            rope_base: call.rope.rope_base,
        };
        self.launch_on(stream, move |raw_stream| {
            attn_prep_multi_launch(raw_stream, raw)
        })
    }

    /// The KV8 append of each row of `call.rows`, on `stream`.
    pub(crate) fn kv8_append_multi(
        &self,
        stream: &DeviceStream,
        call: AppendMultiCall<'_>,
    ) -> Result<(), EngError> {
        self.kv8_append_multi_inner(stream, call, None)
    }

    /// The KV8 append of each row of `call.rows` with the forward Hadamard rotation of `sign_seed`
    /// applied to K and V in registers first. Each row is the bytes of
    /// [`CudaContext::kv8_append_hadamard`] on that row alone. `head_dim` is 128 or 256.
    pub(crate) fn kv8_append_multi_hadamard(
        &self,
        stream: &DeviceStream,
        call: AppendMultiCall<'_>,
        sign_seed: u64,
    ) -> Result<(), EngError> {
        self.kv8_append_multi_inner(stream, call, Some(sign_seed))
    }

    fn kv8_append_multi_inner(
        &self,
        stream: &DeviceStream,
        call: AppendMultiCall<'_>,
        sign_seed: Option<u64>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let n = call.rows.len();
        // The planes of each row hold its own cells; the launch's cell count is the fewest.
        let shape = Kv8Shape {
            rows: n,
            cells: call.rows.min_cells(),
            ..call.shape
        };
        let geometry_ok = (1..=64).contains(&shape.n_kv_head)
            && (32..=1024).contains(&shape.head_dim)
            && shape.head_dim.is_multiple_of(QUANT_GROUP)
            && (1..(1 << 30)).contains(&shape.cells)
            && (shape.ring == 0 || (1..=shape.cells).contains(&shape.ring));
        if !geometry_ok {
            return Err(rule(
                "shape",
                "kv heads, head_dim or cells are outside the limits, or the planes are a ring",
            ));
        }
        if sign_seed.is_some() && ![128, 256].contains(&shape.head_dim) {
            return Err(rule(
                "head_dim",
                "the Hadamard rotation needs head_dim 128 or 256",
            ));
        }
        require_fit("k", &call.k, shape.row_bytes(), 4)?;
        require_fit("v", &call.v, shape.row_bytes(), 4)?;
        check_planes(call.rows, &shape, true)?;
        let per_cell = (
            shape.n_kv_head * shape.head_dim,
            shape.n_kv_head * (shape.head_dim / QUANT_GROUP) * 2,
        );
        apart_from_rows_per_cell(call.rows, "k", &call.k, shape.row_bytes(), per_cell)?;
        apart_from_rows_per_cell(call.rows, "v", &call.v, shape.row_bytes(), per_cell)?;
        let raw = AppendMultiRaw {
            k: self.raw_range(&call.k)?,
            v: self.raw_range(&call.v)?,
            table: self.raw_range(&call.rows.range()?)?,
            n,
            n_kv_head: shape.n_kv_head,
            head_dim: shape.head_dim,
            cells: shape.cells,
            code_scale: match shape.code_scale {
                Kv8CodeScale::StoredHalf => 1,
                Kv8CodeScale::UnroundedF32 => 2,
            },
            ring: shape.ring,
        };
        self.launch_on(stream, move |raw_stream| match sign_seed {
            Some(seed) => kv8_append_multi_hadamard_launch(raw_stream, raw, seed),
            None => kv8_append_multi_launch(raw_stream, raw),
        })
    }

    /// The KV8 decode attention of each row of `call.rows`, on `stream`.
    pub(crate) fn attn_decode_q8_multi(
        &self,
        stream: &DeviceStream,
        call: DecodeMultiCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_q8_multi_inner(stream, call, None, false)
    }

    /// The KV8 decode attention of each row of `call.rows` with the fused Hadamard form of
    /// `sign_seed`. The query of each row is rotated and pre-scaled in registers. The combine
    /// applies the inverse rotation and the gate of `call.proj`. Each row is the bytes of
    /// [`CudaContext::attn_decode_q8_hadamard`] on that row alone.
    pub(crate) fn attn_decode_q8_multi_hadamard(
        &self,
        stream: &DeviceStream,
        call: DecodeMultiCall<'_>,
        sign_seed: u64,
    ) -> Result<(), EngError> {
        self.attn_decode_q8_multi_inner(stream, call, Some(sign_seed), false)
    }

    /// The KV8 decode attention of each row with the single-row decode's short rule on. A row
    /// with a position word below 256 runs the short kernel. Every row takes the split plan of
    /// its own position bucket. Each row's output is the bytes of
    /// [`CudaContext::attn_decode_q8_with_q8`] on that row alone. This launch writes no q8 row.
    /// A window or a ring keeps every row on the split kernels.
    pub(crate) fn attn_decode_q8_multi_short(
        &self,
        stream: &DeviceStream,
        call: DecodeMultiCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_q8_multi_inner(stream, call, None, true)
    }

    fn attn_decode_q8_multi_inner(
        &self,
        stream: &DeviceStream,
        call: DecodeMultiCall<'_>,
        sign_seed: Option<u64>,
        short_rows: bool,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let n = call.rows.len();
        let shape = &call.shape;
        same_rows("decode", shape.m, n)?;
        // Each row's planes hold its own cells; the call's `shape.cells` is not read.
        let cells = call.rows.min_cells();
        check_decode_multi_geometry(shape, cells, call.scale)?;
        check_decode_multi_split_span(&call, cells)?;
        check_decode_multi_ranges(&call, n, cells)?;
        let raw = DecodeMultiRaw {
            q: self.raw_range(&call.q)?,
            proj: call.proj.as_ref().map(|p| self.raw_range(p)).transpose()?,
            table: self.raw_range(&call.rows.range()?)?,
            part: self.raw_range(&call.part)?,
            out: self.raw_range(&call.out)?,
            n,
            ld: shape.ld,
            heads: [shape.n_head, shape.n_kv_head],
            head_dim: shape.head_dim,
            cells,
            split: [call.split.max_splits, call.split.min_keys],
            span: [call.span.window as usize, call.span.ring as usize],
            scale: call.scale,
        };
        self.launch_on(stream, move |raw_stream| match sign_seed {
            Some(seed) => attn_decode_q8_multi_hadamard_launch(raw_stream, raw, seed),
            None if short_rows => attn_decode_q8_multi_short_launch(raw_stream, raw),
            None => attn_decode_q8_multi_launch(raw_stream, raw),
        })
    }
}

fn check_decode_multi_geometry(
    shape: &AttnQ8Shape,
    cells: usize,
    scale: f32,
) -> Result<(), EngError> {
    let group_ok = shape.n_head == shape.n_kv_head * GROUP
        || shape.n_head == shape.n_kv_head * 4
        || (shape.head_dim == 128 && shape.n_head == shape.n_kv_head * 16);
    let shape_ok = group_ok
        && (1..=64).contains(&shape.n_kv_head)
        && (shape.head_dim == 128 || shape.head_dim == 256)
        && (1..(1 << 30)).contains(&cells)
        && scale > 0.0
        && scale < 1e30;
    if !shape_ok {
        return Err(rule(
            "shape",
            "the geometry, split plan or span is outside the limits",
        ));
    }
    Ok(())
}

fn check_decode_multi_split_span(call: &DecodeMultiCall<'_>, cells: usize) -> Result<(), EngError> {
    let split_ok = (1..=128).contains(&call.split.max_splits)
        && call.split.min_keys >= 64
        && call.split.min_keys.is_multiple_of(64)
        && call.split.min_keys <= (1 << 20);
    let span_ok = call.span.window >= 0
        && call.span.ring >= 0
        && (call.span.ring == 0
            || (call.span.window > 0
                && call.span.ring <= cells as i64
                && call.span.ring >= call.span.window));
    if !(split_ok && span_ok) {
        return Err(rule(
            "shape",
            "the geometry, split plan or span is outside the limits",
        ));
    }
    Ok(())
}

fn check_decode_multi_ranges(
    call: &DecodeMultiCall<'_>,
    n: usize,
    cells: usize,
) -> Result<(), EngError> {
    let shape = &call.shape;
    let f = size_of::<f32>();
    let width = shape.n_head * shape.head_dim;
    require_fit("q", &call.q, n * width * f, 16)?;
    require_fit("out", &call.out, n * width * f, 4)?;
    let part_bytes =
        attn_q8_part_bytes_for(n, shape.n_head, shape.head_dim, call.split.max_splits)?;
    require_fit("part", &call.part, part_bytes, 16)?;
    let plane = Kv8Shape::linear(
        n,
        shape.n_kv_head,
        shape.head_dim,
        cells,
        Kv8CodeScale::StoredHalf,
    );
    check_planes(call.rows, &plane, false)?;
    let proj_bytes = match &call.proj {
        Some(proj) => {
            if shape.ld < shape.n_head * 2 * shape.head_dim {
                return Err(rule("shape", "ld does not hold the gate columns"));
            }
            let bytes = ((n - 1) * shape.ld + shape.n_head * 2 * shape.head_dim) * f;
            require_fit("proj", proj, bytes, 4)?;
            bytes
        }
        None => 0,
    };
    let out = Claim::of("out", &call.out, n * width * f);
    let part = Claim::of("part", &call.part, part_bytes);
    require_apart(&out, &part)?;
    require_apart(&out, &Claim::of("q", &call.q, n * width * f))?;
    require_apart(&part, &Claim::of("q", &call.q, n * width * f))?;
    if let Some(proj) = &call.proj {
        let claim = Claim::of("proj", proj, proj_bytes);
        require_apart(&out, &claim)?;
        require_apart(&part, &claim)?;
    }
    let per_cell = (
        shape.n_kv_head * shape.head_dim,
        shape.n_kv_head * (shape.head_dim / QUANT_GROUP) * 2,
    );
    apart_from_table(call.rows, "out", &call.out, n * width * f)?;
    apart_from_table(call.rows, "part", &call.part, part_bytes)?;
    apart_from_rows_per_cell(call.rows, "out", &call.out, n * width * f, per_cell)?;
    apart_from_rows_per_cell(call.rows, "part", &call.part, part_bytes, per_cell)?;
    Ok(())
}

impl CudaContext {
    /// The Gemma decode attention of each row of `call.rows`, on `stream`.
    pub(crate) fn attn_decode_gemma_multi(
        &self,
        stream: &DeviceStream,
        call: DecodeGemmaMultiCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_gemma_multi_with_q8(stream, call, None)
    }

    /// Runs `attn_decode_gemma_multi`. A `Some` value for `out_q8` also packs `block_q8_1` output
    /// rows in the same single-pass or combine launch (`(n_q_head * head_dim) % 512 == 0`).
    pub(crate) fn attn_decode_gemma_multi_with_q8(
        &self,
        stream: &DeviceStream,
        call: DecodeGemmaMultiCall<'_>,
        out_q8: Option<DeviceRange<'_>>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let n = call.rows.len();
        admit_gemma_heads(call.n_q_head, call.n_kv_head)?;
        // Each row's planes hold its own cells; the window and the ring must fit the fewest.
        let cells = call.rows.min_cells();
        let shape_ok = (call.head_dim == 256 || call.head_dim == 512)
            && (1..(1 << 30)).contains(&cells)
            && call.window <= cells
            && call.scale.is_finite()
            && call.scale.abs() < 1e30;
        let ring_ok = crate::family::kv_ring::ring_admits(call.ring, call.window, 1, cells);
        if !(shape_ok && ring_ok) {
            return Err(rule(
                "shape",
                "the geometry, window or ring is outside the limits",
            ));
        }
        let f = size_of::<f32>();
        let width = call.n_q_head * call.head_dim;
        let q_bytes = n * width * f;
        require_fit("q", &call.q, q_bytes, 4)?;
        require_fit("out", &call.out, q_bytes, 4)?;
        let plane = Kv8Shape {
            rows: n,
            n_kv_head: call.n_kv_head,
            head_dim: call.head_dim,
            cells,
            code_scale: Kv8CodeScale::StoredHalf,
            ring: 0,
            window: 0,
        };
        check_planes(call.rows, &plane, false)?;
        let out = Claim::of("out", &call.out, q_bytes);
        require_apart(&out, &Claim::of("q", &call.q, q_bytes))?;
        let mut part_raw = None;
        let mut split = [1, 8];
        if let Some(plan) = &call.split {
            if !(1..=128).contains(&plan.max_splits) || plan.min_keys < 8 {
                return Err(rule(
                    "split",
                    "max_splits is 1 to 128 and min_keys at least 8",
                ));
            }
            let part_bytes = n * call.n_q_head * plan.max_splits * (2 + call.head_dim) * f;
            require_fit("part", &plan.part, part_bytes, 16)?;
            let part = Claim::of("part", &plan.part, part_bytes);
            require_apart(&out, &part)?;
            require_apart(&part, &Claim::of("q", &call.q, q_bytes))?;
            part_raw = Some(self.raw_range(&plan.part)?);
            split = [plan.max_splits, plan.min_keys];
        }
        let per_cell = (
            call.n_kv_head * call.head_dim,
            call.n_kv_head * (call.head_dim / QUANT_GROUP) * 2,
        );
        apart_from_table(call.rows, "out", &call.out, q_bytes)?;
        apart_from_rows_per_cell(call.rows, "out", &call.out, q_bytes, per_cell)?;
        apart_from_rows(call.rows, "q", &call.q, q_bytes, None)?;
        if let Some(plan) = &call.split {
            let part_bytes = n * call.n_q_head * plan.max_splits * (2 + call.head_dim) * f;
            apart_from_table(call.rows, "part", &plan.part, part_bytes)?;
            apart_from_rows_per_cell(call.rows, "part", &plan.part, part_bytes, per_cell)?;
        }
        let q8_raw = match &out_q8 {
            Some(q8) => {
                if !width.is_multiple_of(512) {
                    return Err(rule("out_q8", "width is not a multiple of 512"));
                }
                let q8_bytes = crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes(width, n)
                    .ok_or_else(|| rule("out_q8", "size overflows"))?;
                require_fit("out_q8", q8, q8_bytes, 4)?;
                let q8_claim = Claim::of("out_q8", q8, q8_bytes);
                apart_from_table(call.rows, "out_q8", q8, q8_bytes)?;
                require_apart(&q8_claim, &out)?;
                require_apart(&q8_claim, &Claim::of("q", &call.q, q_bytes))?;
                if let Some(plan) = &call.split {
                    let part_bytes = n * call.n_q_head * plan.max_splits * (2 + call.head_dim) * f;
                    require_apart(&q8_claim, &Claim::of("part", &plan.part, part_bytes))?;
                }
                apart_from_rows_per_cell(call.rows, "out_q8", q8, q8_bytes, per_cell)?;
                Some(self.raw_range(q8)?)
            }
            None => None,
        };
        let raw = GemmaMultiRaw {
            q: self.raw_range(&call.q)?,
            table: self.raw_range(&call.rows.range()?)?,
            part: part_raw,
            out: self.raw_range(&call.out)?,
            n,
            heads: [call.n_q_head, call.n_kv_head],
            head_dim: call.head_dim,
            cells,
            window: call.window,
            ring: call.ring,
            split,
            scale: call.scale,
        };
        self.launch_on(stream, move |raw_stream| match q8_raw {
            Some(q8) => attn_decode_gemma_multi_launch_q8(raw_stream, raw, q8),
            None => attn_decode_gemma_multi_launch(raw_stream, raw),
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;

/// The fp16 append of `rows.len()` rows: `k` and `v` are f32 `[n][n_kv_head][head_dim]`. A row's
/// planes are its `k_codes` and `v_codes`, fp16 `[cells][n_kv_head][head_dim]`. Its scale planes
/// are not read.
pub(crate) struct Append16MultiCall<'b> {
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) rows: &'b KvRows<'b>,
    /// 0: cell = position. R > 0: cell = position % R, the cache of a sliding layer.
    pub(crate) ring: usize,
}

/// Bytes of one cell of an fp16 plane: `[n_kv_head][head_dim]` halves.
fn plane16_per_cell(n_kv_head: usize, head_dim: usize) -> Result<usize, EngError> {
    n_kv_head
        .checked_mul(head_dim)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| rule("size overflow", "the fp16 plane size overflows"))
}

/// Every row's fp16 planes hold the geometry at `align` bytes. The decode loads a key as 8 bytes,
/// and its single-sequence entry demands 16. The append stores halves and needs 4. For `write`, no
/// plane byte overlaps another row's plane or the same row's other plane.
fn check_planes16(
    rows: &KvRows<'_>,
    per_cell: usize,
    align: usize,
    write: bool,
) -> Result<(), EngError> {
    // Each row's planes hold its own cells.
    for row in &rows.rows {
        let bytes = per_cell * row.cells;
        require_fit("k_codes", &row.k_codes, bytes, align)?;
        require_fit("v_codes", &row.v_codes, bytes, align)?;
    }
    if !write {
        return Ok(());
    }
    let mut claims = Vec::with_capacity(rows.rows.len() * 2);
    for row in &rows.rows {
        let bytes = per_cell * row.cells;
        claims.push(Claim::of("k_codes", &row.k_codes, bytes));
        claims.push(Claim::of("v_codes", &row.v_codes, bytes));
    }
    for (i, claim) in claims.iter().enumerate() {
        for other in &claims[i + 1..] {
            require_apart(claim, other)?;
        }
    }
    Ok(())
}

impl CudaContext {
    /// The fp16 append of each row of `call.rows`, on `stream`.
    pub(crate) fn kv16_append_multi(
        &self,
        stream: &DeviceStream,
        call: Append16MultiCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let n = call.rows.len();
        let cells = call.rows.min_cells();
        let geometry_ok = (1..=64).contains(&call.n_kv_head)
            && (32..=1024).contains(&call.head_dim)
            && call.head_dim.is_multiple_of(32)
            && (1..(1 << 30)).contains(&cells)
            && (call.ring == 0 || (1..=cells).contains(&call.ring));
        if !geometry_ok {
            return Err(rule(
                "shape",
                "kv heads, head_dim or cells are outside the limits",
            ));
        }
        let row_bytes = n * call.n_kv_head * call.head_dim * size_of::<f32>();
        require_fit("k", &call.k, row_bytes, 4)?;
        require_fit("v", &call.v, row_bytes, 4)?;
        let per_cell = plane16_per_cell(call.n_kv_head, call.head_dim)?;
        check_planes16(call.rows, per_cell, 4, true)?;
        apart_from_rows_per_cell(call.rows, "k", &call.k, row_bytes, (per_cell, 0))?;
        apart_from_rows_per_cell(call.rows, "v", &call.v, row_bytes, (per_cell, 0))?;
        let raw = Append16MultiRaw {
            k: self.raw_range(&call.k)?,
            v: self.raw_range(&call.v)?,
            table: self.raw_range(&call.rows.range()?)?,
            n,
            n_kv_head: call.n_kv_head,
            head_dim: call.head_dim,
            cells,
            ring: call.ring,
        };
        self.launch_on(stream, move |raw_stream| {
            kv16_append_multi_launch(raw_stream, raw)
        })
    }

    /// The fp16 decode attention of each row of `call.rows`, on `stream`. The call matches
    /// [`Self::attn_decode_q8_multi`]. The planes are the fp16 planes of `kv16_append_multi`. The
    /// split rule matches the single-sequence fp16 entry (`min_keys` a multiple of 32).
    pub(crate) fn attn_decode_multi(
        &self,
        stream: &DeviceStream,
        call: DecodeMultiCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let n = call.rows.len();
        let shape = &call.shape;
        same_rows("decode", shape.m, n)?;
        let cells = call.rows.min_cells();
        let shape_ok = (shape.n_head == shape.n_kv_head * GROUP
            || shape.n_head == shape.n_kv_head * 16)
            && (1..=64).contains(&shape.n_kv_head)
            && (shape.head_dim == 128 || shape.head_dim == 256)
            && (1..(1 << 30)).contains(&cells)
            && (1..=128).contains(&call.split.max_splits)
            && call.split.min_keys >= 32
            && call.split.min_keys.is_multiple_of(32)
            && call.split.min_keys <= (1 << 20)
            && call.scale > 0.0
            && call.scale < 1e30;
        let span_ok = call.span.window >= 0
            && call.span.ring >= 0
            && (call.span.ring == 0
                || (call.span.window > 0
                    && call.span.ring <= cells as i64
                    && call.span.ring >= call.span.window));
        if !(shape_ok && span_ok) {
            return Err(rule(
                "shape",
                "the geometry, split plan or span is outside the limits",
            ));
        }
        let f = size_of::<f32>();
        let width = shape.n_head * shape.head_dim;
        require_fit("q", &call.q, n * width * f, 16)?;
        require_fit("out", &call.out, n * width * f, 4)?;
        let part_bytes =
            attn_q8_part_bytes(n, shape.n_kv_head, shape.head_dim, call.split.max_splits)?;
        require_fit("part", &call.part, part_bytes, 16)?;
        let per_cell = plane16_per_cell(shape.n_kv_head, shape.head_dim)?;
        check_planes16(call.rows, per_cell, 16, false)?;
        let proj_bytes = match &call.proj {
            Some(proj) => {
                if shape.ld < shape.n_head * 2 * shape.head_dim {
                    return Err(rule("shape", "ld does not hold the gate columns"));
                }
                let bytes = ((n - 1) * shape.ld + shape.n_head * 2 * shape.head_dim) * f;
                require_fit("proj", proj, bytes, 4)?;
                bytes
            }
            None => 0,
        };
        let out = Claim::of("out", &call.out, n * width * f);
        let part = Claim::of("part", &call.part, part_bytes);
        require_apart(&out, &part)?;
        require_apart(&out, &Claim::of("q", &call.q, n * width * f))?;
        require_apart(&part, &Claim::of("q", &call.q, n * width * f))?;
        if let Some(proj) = &call.proj {
            let claim = Claim::of("proj", proj, proj_bytes);
            require_apart(&out, &claim)?;
            require_apart(&part, &claim)?;
        }
        apart_from_table(call.rows, "out", &call.out, n * width * f)?;
        apart_from_table(call.rows, "part", &call.part, part_bytes)?;
        apart_from_rows_per_cell(call.rows, "out", &call.out, n * width * f, (per_cell, 0))?;
        apart_from_rows_per_cell(call.rows, "part", &call.part, part_bytes, (per_cell, 0))?;
        let raw = DecodeMultiRaw {
            q: self.raw_range(&call.q)?,
            proj: call.proj.as_ref().map(|p| self.raw_range(p)).transpose()?,
            table: self.raw_range(&call.rows.range()?)?,
            part: self.raw_range(&call.part)?,
            out: self.raw_range(&call.out)?,
            n,
            ld: shape.ld,
            heads: [shape.n_head, shape.n_kv_head],
            head_dim: shape.head_dim,
            cells,
            split: [call.split.max_splits, call.split.min_keys],
            span: [call.span.window as usize, call.span.ring as usize],
            scale: call.scale,
        };
        self.launch_on(stream, move |raw_stream| {
            attn_decode_multi_launch(raw_stream, raw)
        })
    }
}

#[cfg(test)]
mod layer_table_cache_tests {
    use super::LayerTableCache;

    fn fill(cache: &mut LayerTableCache, bytes: &[u8], lens: &[usize], spans: &[(usize, usize)]) {
        cache.begin();
        cache.cur_bytes.extend_from_slice(bytes);
        cache.cur_lens.extend_from_slice(lens);
        cache.spans.extend_from_slice(spans);
    }

    #[test]
    fn layer_table_cache_misses_on_every_key_field_including_regrouped_spans() {
        let mut cache = LayerTableCache::default();
        let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let lens = [16, 16, 16, 16];
        let spans_2x2 = [(0, 16), (16, 16)];
        let spans_1x3 = [(0, 8), (8, 24)];

        fill(&mut cache, &bytes, &lens, &spans_2x2);
        assert!(!cache.is_hit(7, 0x1000, 64));
        cache.commit(7, 0x1000, 64);
        assert_eq!(cache.spans, spans_2x2);

        // Identical key hits.
        fill(&mut cache, &bytes, &lens, &spans_2x2);
        assert!(cache.is_hit(7, 0x1000, 64));

        // Different stream, table address, or table byte length misses.
        assert!(!cache.is_hit(8, 0x1000, 64));
        assert!(!cache.is_hit(7, 0x2000, 64));
        assert!(!cache.is_hit(7, 0x1000, 128));

        // Same flat bytes and lens but regrouped layer spans must miss so disjointness re-runs.
        fill(&mut cache, &bytes, &lens, &spans_1x3);
        assert!(!cache.is_hit(7, 0x1000, 64));

        // Different range lengths with identical bytes must miss.
        fill(&mut cache, &bytes, &[16, 32, 16, 16], &spans_2x2);
        assert!(!cache.is_hit(7, 0x1000, 64));

        // Different serialized bytes with identical lens and spans must miss.
        fill(&mut cache, &[9, 2, 3, 4, 5, 6, 7, 8], &lens, &spans_2x2);
        assert!(!cache.is_hit(7, 0x1000, 64));

        // Clearing invalidates prior state.
        cache.clear();
        fill(&mut cache, &bytes, &lens, &spans_2x2);
        assert!(!cache.is_hit(7, 0x1000, 64));
    }
}
