//! The sparse attention of Qwen3.8 Flash-Next QSA on the device. The formula
//! and layouts are in `native/resident/qsa_attn.h`. They follow the host
//! `attend_selected` of `family::qwen::flash_next::qsa`.
//!
//! [`CudaContext::qsa_attn`] queues gated attention for each of `m` consecutive tokens (one in
//! decode, a chunk in prefill). Each query head attends over the positions its selection names: the
//! `ratio` positions of each chosen block (`qsa_select`'s output) and the open tail. q comes from
//! `attn_prep` (normed, rotated, not scaled), keys and values from its fp16 cache, and gates from
//! the projection row. The call splits the attended positions over `max_splits` blocks per kv head.
//! `part` is their scratch.
//!
//! The call allocates nothing, copies nothing, and never synchronizes. A fault in the queued work
//! surfaces at the next synchronize of the stream. The output is valid only to work queued later on
//! the same stream, or after the stream synchronizes.
//!
//! The position (of the first token) follows [`QsaPosition`]. This wrapper checks a host value
//! (`position + m <= rows`). The device checks a device word. A word outside the cache makes every
//! output NaN. A chosen block that is not a completed block makes its token's output NaN. Either
//! case raises status bits 4. For any token, the kernel reads no cache row past its position.
//!
//! Every refusal returns `BadRequest` before any native call. The reason is that any native status
//! other than an allocation failure latches the backend terminal. A refused call changes nothing.
#![cfg_attr(
    not(test),
    expect(dead_code, reason = "staged for the Flash-Next CUDA step")
)]

use std::ffi::c_int;

use crate::EngError;
use crate::family::kv_ring::ring_admits;
use crate::kernels::cuda::context::{Claim, require_fit};
/// The limits the QSA attention kernel admits, published for the step's capability check.
pub(crate) use crate::kernels::cuda::native::resident::qsa_attn::{
    QSA_ATTN_HEAD, QSA_ATTN_MAX_BUDGET, QSA_ATTN_MAX_GROUP, QSA_ATTN_MAX_KV_HEADS,
    QSA_ATTN_MAX_RATIO, QSA_ATTN_MAX_ROWS, QSA_ATTN_MAX_SPLITS, QSA_ATTN_PART_STRIDE,
};
use crate::kernels::cuda::native::resident::qsa_attn::{
    QsaAttnBytes, QsaAttnDims, QsaAttnRaw, qsa_attn_launch,
};
use crate::kernels::cuda::resident::qsa_index::{
    QsaPosition, check_tokens, position_word, require_all_apart,
};
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};

/// The geometry of one layer's call. It covers `m` tokens and `n_head` query heads over `n_kv_head`
/// kv heads of 256 values. It also sets a cache of `rows` positions, blocks of `ratio` positions,
/// and at most `budget_blocks` chosen blocks per token. `max_splits` sets the splits of each
/// token's attended positions per kv head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QsaAttnShape {
    pub(crate) m: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) rows: usize,
    pub(crate) ratio: usize,
    pub(crate) budget_blocks: usize,
    pub(crate) max_splits: usize,
}

impl QsaAttnShape {
    fn dims(self) -> QsaAttnDims {
        QsaAttnDims {
            m: self.m,
            n_head: self.n_head,
            n_kv_head: self.n_kv_head,
            rows: self.rows,
            ratio: self.ratio,
            budget_blocks: self.budget_blocks,
            max_splits: self.max_splits,
        }
    }

    /// The scratch `part` of a call, in bytes.
    pub(crate) fn part_bytes(self) -> Result<usize, EngError> {
        Ok(check_shape(self, F16)?.part)
    }
}

/// One call uses these buffers. `q` is f32 `[m][n_head][256]`, and `proj` holds the f32 projection
/// rows `[m][ld]` (head `h`'s gate at column `h * 512 + 256`). The caches are
/// `[rows][n_kv_head][256]` (fp16 for `qsa_attn`, f32 for `qsa_attn_exact`). `chosen` is i32
/// `[m][budget_blocks]`. `part` is scratch, and the kernel writes `out` f32 `[m][n_head][256]`.
pub(crate) struct QsaAttnCall<'b> {
    pub(crate) shape: QsaAttnShape,
    pub(crate) ld: usize,
    pub(crate) scale: f32,
    pub(crate) position: QsaPosition<'b>,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) chosen: DeviceRange<'b>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) status: Option<DeviceRange<'b>>,
}

/// One stored key or value of the QSA caches, in bytes.
const F16: usize = 2;
/// The f32 caches of [`CudaContext::qsa_attn_exact`].
const F32: usize = 4;

fn check_shape(shape: QsaAttnShape, cache_element: usize) -> Result<QsaAttnBytes, EngError> {
    check_tokens(shape.m)?;
    shape.dims().bytes(cache_element).ok_or_else(|| {
        EngError::BadRequest(format!(
            "the CUDA QSA attention takes 1 to {QSA_ATTN_MAX_KV_HEADS} kv heads, at most \
             {QSA_ATTN_MAX_GROUP} query heads per kv head, 1 to {QSA_ATTN_MAX_ROWS} cache rows, \
             a block ratio of 1 to {QSA_ATTN_MAX_RATIO}, a budget of 1 to {QSA_ATTN_MAX_BUDGET} \
             blocks and 1 to {QSA_ATTN_MAX_SPLITS} splits, got {shape:?}"
        ))
    })
}

/// The host value of the position and the launch value. A host value needs every token's position
/// to be a cached row, or the call refuses it.
fn admit(shape: QsaAttnShape, position: &QsaPosition<'_>) -> Result<c_int, EngError> {
    let (value, pos0) = match position {
        QsaPosition::Host(value) => (*value, *value),
        QsaPosition::Device { admit, .. } => (*admit, 0),
    };
    if value
        .checked_add(shape.m)
        .is_none_or(|end| end > shape.rows)
    {
        return Err(EngError::BadRequest(format!(
            "the CUDA QSA attention position {value} with {} tokens is outside the cache of {} \
             rows",
            shape.m, shape.rows
        )));
    }
    // Below rows, so below 2^30.
    c_int::try_from(pos0).map_err(|_| EngError::BadRequest("the QSA position overflows".into()))
}

impl CudaContext {
    /// Queues the QSA attention of `call.shape.m` tokens on `stream`.
    ///
    /// Returns `BadRequest` for a stream or buffer of another adapter, or a geometry or token count
    /// outside the limits. It also refuses an `ld` below `n_head * 512` or past i32, or a
    /// non-finite `scale`. It refuses a position whose tokens do not fit the cache. It refuses a
    /// short or misaligned range (16 bytes for q and the caches, 4 for the rest). It also refuses
    /// a written range that overlaps another range.
    pub(crate) fn qsa_attn(
        &self,
        stream: &DeviceStream,
        call: QsaAttnCall<'_>,
    ) -> Result<(), EngError> {
        self.qsa_attn_in(stream, call, F16)
    }

    /// Queues the QSA attention of `qsa_attn` over f32 caches `[rows][n_kv_head][256]`: the same
    /// arithmetic on keys and values that were not rounded at the store. The same refusals as
    /// `qsa_attn`, with the caches sized as f32.
    pub(crate) fn qsa_attn_exact(
        &self,
        stream: &DeviceStream,
        call: QsaAttnCall<'_>,
    ) -> Result<(), EngError> {
        self.qsa_attn_in(stream, call, F32)
    }

    fn qsa_attn_in(
        &self,
        stream: &DeviceStream,
        call: QsaAttnCall<'_>,
        cache_element: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_qsa_attn(&call, cache_element)?;
        self.launch_on(stream, move |stream_raw| qsa_attn_launch(stream_raw, raw))
    }

    fn plan_qsa_attn<'b>(
        &self,
        call: &QsaAttnCall<'b>,
        cache_element: usize,
    ) -> Result<QsaAttnRaw<'b>, EngError> {
        let shape = call.shape;
        let need = check_shape(shape, cache_element)?;
        let proj = shape.dims().proj_bytes(call.ld).ok_or_else(|| {
            EngError::BadRequest(format!(
                "the CUDA QSA attention row of {} floats cannot hold {} heads of query and gate, \
                 or exceeds i32",
                call.ld, shape.n_head
            ))
        })?;
        if !call.scale.is_finite() {
            return Err(EngError::BadRequest(format!(
                "the CUDA QSA attention scale must be finite, got {}",
                call.scale
            )));
        }
        let pos0 = admit(shape, &call.position)?;
        let word = position_word(&call.position)?;
        require_fit("q", &call.q, need.q, 16)?;
        require_fit("proj", &call.proj, proj, 4)?;
        require_fit("k_cache", &call.k_cache, need.cache, 16)?;
        require_fit("v_cache", &call.v_cache, need.cache, 16)?;
        require_fit("chosen", &call.chosen, need.chosen, 4)?;
        require_fit("part", &call.part, need.part, 4)?;
        require_fit("out", &call.out, need.out, 4)?;
        if let Some(status) = &call.status {
            require_fit("status", status, 4, 4)?;
        }
        let mut written = vec![
            Claim::of("part", &call.part, need.part),
            Claim::of("out", &call.out, need.out),
        ];
        written.extend(call.status.as_ref().map(|s| Claim::of("status", s, 4)));
        let mut read = vec![
            Claim::of("q", &call.q, need.q),
            Claim::of("proj", &call.proj, proj),
            Claim::of("k_cache", &call.k_cache, need.cache),
            Claim::of("v_cache", &call.v_cache, need.cache),
            Claim::of("chosen", &call.chosen, need.chosen),
        ];
        read.extend(word.map(|w| Claim::of("pos", w, 4)));
        require_all_apart(&written, &read)?;
        Ok(QsaAttnRaw {
            dims: shape.dims(),
            ld: call.ld,
            scale: call.scale,
            pos0,
            q: self.raw_range(&call.q)?,
            proj: self.raw_range(&call.proj)?,
            k_cache: self.raw_range(&call.k_cache)?,
            v_cache: self.raw_range(&call.v_cache)?,
            chosen: self.raw_range(&call.chosen)?,
            pos: word.map(|w| self.raw_range(w)).transpose()?,
            part: self.raw_range(&call.part)?,
            out: self.raw_range(&call.out)?,
            status: call
                .status
                .as_ref()
                .map(|s| self.raw_range(s))
                .transpose()?,
            kv_f32: cache_element == F32,
        })
    }
}

/// The geometry of one two-zone call (#644, S3). A consumer query row reads two K/V zones.
/// It reads its own K/V from a bounded plane and long-range K/V from a donor plane.
/// It carries the geometry of [`QsaAttnShape`] plus the zone rule. `window` counts the own
/// positions. `sink` counts the pinned leading positions. The own plane has
/// `sink + ring_capacity` rows. A position `p` at or above `sink` lives at row
/// `sink + (p - sink) % ring_capacity`. `donor_rows` counts the donor plane rows.
/// `rank` sets the rank of the adapter residual. Zero leaves the residual out.
///
/// No executor builds a call from this plan yet. S3c device tests and S4 construct it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QsaDonorShape {
    pub(crate) m: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) ratio: usize,
    pub(crate) budget_blocks: usize,
    pub(crate) max_splits: usize,
    pub(crate) window: usize,
    pub(crate) sink: usize,
    /// Ring cells of the own plane, `R`.
    pub(crate) ring_capacity: usize,
    pub(crate) donor_rows: usize,
    pub(crate) rank: usize,
}

/// Provisional rank limit for the adapter residual. The S3d combine stage has no kernel yet.
/// S3d sets the value.
const QSA_DONOR_MAX_RANK: usize = 64;

/// The bytes each range of a two-zone call touches. `N` is `n_kv_head * 256`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QsaDonorBytes {
    pub(crate) q: usize,
    /// Bytes of the `m` projection rows, `ld` floats apart.
    pub(crate) proj: usize,
    /// Bytes of one consumer cache (`k_own`, `v_own`), `sink + R` rows.
    pub(crate) own_cache: usize,
    /// Bytes of one donor cache (`k_donor`, `v_donor`), `donor_rows` rows.
    pub(crate) donor_cache: usize,
    pub(crate) chosen: usize,
    /// Bytes of one split scratch (`part`, `part_donor`).
    pub(crate) part: usize,
    /// Bytes of the donor output of every token, `m * n_head * 258` floats.
    pub(crate) donor_out: usize,
    pub(crate) out: usize,
    /// Bytes of the key map, `N * N` floats.
    pub(crate) m_k: usize,
    /// Bytes of the packed value map, `n_kv_head * N * 256` floats.
    pub(crate) m_v: usize,
    /// Bytes of one of the four `[n_head][256][rank]` residual weights.
    pub(crate) residual: usize,
    /// Bytes of one of the two `[n_head][rank][256]` residual weights.
    pub(crate) residual_t: usize,
}

impl QsaDonorShape {
    /// The zone rule treats a window of zero positions as one position.
    fn window(&self) -> usize {
        self.window.max(1)
    }

    /// The row of the consumer plane that holds `position`. The first `sink` positions are
    /// pinned, and the rest live in the ring.
    ///
    /// A shape that fails [`QsaDonorShape::check`] has no ring, and this panics for a position at
    /// or above `sink`. Every caller admits the shape first.
    pub(crate) fn own_row(&self, position: usize) -> usize {
        if position < self.sink {
            position
        } else {
            self.sink + (position - self.sink) % self.ring_capacity
        }
    }

    /// The bytes of a call with caches of `cache_element` bytes, or `None` outside the limits of
    /// [`QsaDonorShape::check`].
    pub(crate) fn bytes(&self, cache_element: usize) -> Option<QsaDonorBytes> {
        if !self.check() {
            return None;
        }
        let base = QsaAttnShape {
            m: self.m,
            n_head: self.n_head,
            n_kv_head: self.n_kv_head,
            rows: self.donor_rows,
            max_splits: self.max_splits,
            ratio: self.ratio,
            budget_blocks: self.budget_blocks,
        }
        .dims();
        let need = base.bytes(cache_element)?;
        let n = self.n_kv_head * QSA_ATTN_HEAD;
        let own_rows = self.sink + self.ring_capacity;
        Some(QsaDonorBytes {
            q: need.q,
            proj: need.gates,
            own_cache: own_rows * self.n_kv_head * QSA_ATTN_HEAD * cache_element,
            donor_cache: need.cache,
            chosen: need.chosen,
            part: need.part,
            donor_out: self.m * self.n_head * QSA_ATTN_PART_STRIDE * 4,
            out: need.out,
            m_k: n * n * 4,
            m_v: self.n_kv_head * n * QSA_ATTN_HEAD * 4,
            residual: self.n_head * QSA_ATTN_HEAD * self.rank * 4,
            residual_t: self.n_head * self.rank * QSA_ATTN_HEAD * 4,
        })
    }

    /// The extent of the `m` projection rows `ld` floats apart, or `None` for an `ld` past `c_int`
    /// or narrower than the query and gate columns.
    fn proj_bytes(&self, ld: usize, cache_element: usize) -> Option<usize> {
        let gates = self.bytes(cache_element)?.proj;
        c_int::try_from(ld).ok()?;
        (ld * 4 >= gates).then_some((self.m - 1) * ld * 4 + gates)
    }

    /// Reports whether the zone geometry fits the plan.
    /// The own plane is a ring of at least one cell. It holds the window while the writer appends
    /// the chunk. Every position at or below `row - window` lies in a completed block.
    /// The rank stays within the provisional limit for S3d.
    pub(crate) fn check(&self) -> bool {
        self.base().inside()
            && self.ring_capacity >= 1
            && self
                .sink
                .checked_add(self.ring_capacity)
                .is_some_and(|rows| {
                    rows <= QSA_ATTN_MAX_ROWS
                        && ring_admits(
                            self.ring_capacity,
                            self.window(),
                            self.m,
                            self.ring_capacity,
                        )
                })
            && self.ratio <= self.window() + 1
            && self.rank <= QSA_DONOR_MAX_RANK
    }

    /// The single-zone shape of the donor side: the same tokens, heads, blocks and splits over
    /// the donor plane.
    fn base(&self) -> QsaAttnDims {
        QsaAttnDims {
            m: self.m,
            n_head: self.n_head,
            n_kv_head: self.n_kv_head,
            rows: self.donor_rows,
            ratio: self.ratio,
            budget_blocks: self.budget_blocks,
            max_splits: self.max_splits,
        }
    }
}

/// The per-K/V-head packed copy of the adapter's value map. `m_v` is row-major `[N, N]` over
/// all K/V heads. Block `kv` of the mapped output reads the column block `kv * 256..(kv + 1) * 256`,
/// so the copy holds, for each K/V head, those columns of every row: `[n_kv_head][N][256]`.
pub(crate) fn pack_m_v(m_v: &[f32], n_kv_head: usize) -> Vec<f32> {
    let n = n_kv_head * QSA_ATTN_HEAD;
    let d = QSA_ATTN_HEAD;
    (0..n_kv_head)
        .flat_map(|kv| {
            (0..n).flat_map(move |row| {
                let base = row * n + kv * d;
                m_v[base..base + d].iter().copied()
            })
        })
        .collect()
}

/// One two-zone call uses these buffers. `q` is f32 `[m][n_head][256]`.
/// `proj` holds the f32 projection rows `[m][ld]`. `chosen` is i32 `[m][budget_blocks]` over
/// the donor cache. `k_own` and `v_own` are the consumer plane `[sink + R][n_kv_head][256]`.
/// `k_donor` and `v_donor` are the donor plane `[donor_rows][n_kv_head][256]`.
/// `part` and `part_donor` hold the split scratch of the two zones.
/// `donor_out` holds the reduced donor output `[m][n_head][258]`. `out` holds the output
/// `[m][n_head][256]`. The adapter buffers follow [`QsaDonorBytes`].
///
/// No executor builds this call yet.
#[derive(Clone, Copy)]
pub(crate) struct QsaDonorCall<'b> {
    pub(crate) shape: QsaDonorShape,
    pub(crate) ld: usize,
    pub(crate) scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) k_own: DeviceRange<'b>,
    pub(crate) v_own: DeviceRange<'b>,
    pub(crate) k_donor: DeviceRange<'b>,
    pub(crate) v_donor: DeviceRange<'b>,
    pub(crate) chosen: DeviceRange<'b>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) part_donor: DeviceRange<'b>,
    pub(crate) donor_out: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) m_k: DeviceRange<'b>,
    pub(crate) m_v: DeviceRange<'b>,
    pub(crate) status: Option<DeviceRange<'b>>,
}

/// Checks the buffers of `call` against its shape and `cache_element` bytes.
/// Each range must hold the bytes its line uses at the alignment of that line.
/// `q` and the caches align to 16 bytes. The other ranges align to 4 bytes.
/// No written range may overlap another range. Returns the bytes the call uses.
pub(crate) fn check_donor_call(
    call: &QsaDonorCall<'_>,
    cache_element: usize,
) -> Result<QsaDonorBytes, EngError> {
    let need = call.shape.bytes(cache_element).ok_or_else(|| {
        EngError::BadRequest(format!(
            "the CUDA two-zone QSA attention needs a ring of at least window + m - 1 cells, a \
             block ratio of at most window + 1, a rank of at most {QSA_DONOR_MAX_RANK} and a donor \
             plane of at most {QSA_ATTN_MAX_ROWS} rows, got {:?}",
            call.shape
        ))
    })?;
    let proj = call.shape.proj_bytes(call.ld, cache_element).ok_or_else(|| {
        EngError::BadRequest(format!(
            "the CUDA two-zone QSA attention row of {} floats cannot hold {} heads of query and \
             gate, or exceeds i32",
            call.ld, call.shape.n_head
        ))
    })?;
    if !call.scale.is_finite() {
        return Err(EngError::BadRequest(format!(
            "the CUDA two-zone QSA attention scale must be finite, got {}",
            call.scale
        )));
    }
    // One line per buffer: its name, its range, the bytes the call uses, its alignment, and
    // whether the call writes it. The fit check and the overlap rule both read this table.
    // The six residual weight ranges of D7 are absent: they arrive with the adapter in S3d.
    let lines = [
        ("q", &call.q, need.q, 16, false),
        ("proj", &call.proj, proj, 4, false),
        ("k_own", &call.k_own, need.own_cache, 16, false),
        ("v_own", &call.v_own, need.own_cache, 16, false),
        ("k_donor", &call.k_donor, need.donor_cache, 16, false),
        ("v_donor", &call.v_donor, need.donor_cache, 16, false),
        ("chosen", &call.chosen, need.chosen, 4, false),
        ("part", &call.part, need.part, 4, true),
        ("part_donor", &call.part_donor, need.part, 4, true),
        ("donor_out", &call.donor_out, need.donor_out, 4, true),
        ("out", &call.out, need.out, 4, true),
        ("m_k", &call.m_k, need.m_k, 16, false),
        ("m_v", &call.m_v, need.m_v, 16, false),
    ];
    let mut written = Vec::with_capacity(5);
    let mut read = Vec::with_capacity(lines.len());
    for (name, range, bytes, align, writes) in lines {
        require_fit(name, range, bytes, align)?;
        let claim = Claim::of(name, range, bytes);
        if writes {
            written.push(claim)
        } else {
            read.push(claim)
        }
    }
    if let Some(status) = &call.status {
        require_fit("status", status, 4, 4)?;
        written.push(Claim::of("status", status, 4));
    }
    require_all_apart(&written, &read)?;
    Ok(need)
}

#[cfg(all(test, feature = "native-cuda"))]
mod donor_device_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod donor_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod tests;
