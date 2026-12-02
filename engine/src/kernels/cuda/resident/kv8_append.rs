//! Safe launch wrapper of the KV8 append: quantizes the post-norm, post-rope k rows and the v rows
//! of one step to the frozen 8-bit KV format (symmetric int8 codes, one fp16 scale per 32 values
//! stored as f16(amax / 127), codes quantized against the explicitly selected stored-half or
//! unrounded-f32 scale; a group whose stored scale is 0 stores codes 0) and appends them to the
//! code and scale planes of `state_layout.rs` (`codes [kv head][cell][head_dim]`,
//! `scales [kv head][cell][head_dim / 32]`, `cell = position`, separate arrays for K and V).
//!
//! The layout follows Strata's k34-kv8 `laguna_kv8_view.hpp` (int8 variant only).
//!
//! [`CudaContext::kv8_append`] queues one kernel on a [`DeviceStream`] and returns;
//! [`CudaContext::kv8_chunk`] is the prefill entry with a host base position. Both allocate
//! nothing, copy nothing and never synchronize; a fault in the queued work surfaces at the next
//! synchronize of the stream and latches the backend there.
//!
//! The decode entry's `pos` word (`StepParams.pos`) is authoritative: token `t` goes to cell
//! `*pos + t`. A word outside `0..=cells - m` is refused on the device exactly as `attn_prep`
//! refuses it: no code and no scale is written and mask 4 is OR-ed into the status word. The
//! chunk entry's base position is a host value, checked here before any native call.
//!
//! Every argument is checked here, before any native call: the rules mirror the `valid_*`
//! functions of `kv8_append.cu`, so the native entries cannot return `INVALID_ARGUMENT` (which
//! would latch the backend). Local rules carry the tag `kv8_append: <rule>` or
//! `kv8_chunk: <rule>`; size, alignment and overlap are refused by `require_fit` and
//! `require_apart` with their own texts.

mod paged;

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::kv8_append::{
    Kv8DataRaw, Kv8Ints, Kv8WordsRaw, kv8_append_hadamard_launch, kv8_append_launch,
    kv8_chunk_hadamard_launch, kv8_chunk_launch,
};

/// Values per fp16 scale: the frozen group of the format.
pub(crate) const GROUP: usize = 32;
/// The least head size (one warp quantizes one group).
pub(crate) const MIN_HEAD_DIM: usize = 32;
/// The most values per head (the block size of the kernel).
pub(crate) const MAX_HEAD_DIM: usize = 1024;
pub(crate) const MAX_N_KV_HEAD: usize = 64;
pub(crate) const MAX_DECODE_ROWS: usize = 16;
/// The most rows of the chunk entry (the grid's y extent).
pub(crate) const MAX_CHUNK_ROWS: usize = 65_535;
pub(crate) const MAX_CELLS: usize = (1 << 30) - 1;

/// The denominator used to encode codes; reconstruction always uses the stored fp16 scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum Kv8CodeScale {
    StoredHalf = 1,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "retained for kv8_append policy tests")
    )]
    UnroundedF32 = 2,
}

/// Geometry of one append: `rows` tokens, `n_kv_head` kv heads, `head_dim` values per head (a
/// multiple of 32, so every group is whole), and `cells` plane cells per head (the KV capacity).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Kv8Shape {
    pub(crate) rows: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cells: usize,
    pub(crate) code_scale: Kv8CodeScale,
    /// 0: cell = position. R > 0: position p goes to cell p % R, the cache of a sliding layer
    /// (`window + rows - 1 <= R <= cells` when `window` is known, else `rows <= R <= cells`);
    /// `pos` is then bounded by the position range, not by `cells`.
    pub(crate) ring: usize,
    /// The positions a query reaches in a ring's layer, 0 when unknown (a linear plane, or a
    /// caller that checks the margin itself). With a window the launch refuses an append wider
    /// than the ring's margin (`window + rows - 1 <= ring`), the rule attention reads by.
    pub(crate) window: usize,
}

impl Kv8Shape {
    /// The shape of a plane that holds one cell per position.
    pub(crate) fn linear(
        rows: usize,
        n_kv_head: usize,
        head_dim: usize,
        cells: usize,
        code_scale: Kv8CodeScale,
    ) -> Self {
        Self {
            rows,
            n_kv_head,
            head_dim,
            cells,
            code_scale,
            ring: 0,
            window: 0,
        }
    }

    /// The shape of one layer's plane for a context of `context` positions, from the layer's ring
    /// geometry: the one place a ring's cells and kernel argument are derived. A layer whose
    /// window covers the whole context is a linear plane.
    pub(crate) fn of_layer(
        geometry: crate::family::kv_ring::KvRing,
        context: usize,
        rows: usize,
        n_kv_head: usize,
        head_dim: usize,
        code_scale: Kv8CodeScale,
    ) -> Self {
        Self {
            rows,
            n_kv_head,
            head_dim,
            cells: geometry.cells(context),
            code_scale,
            ring: geometry.kernel_ring(context),
            window: if geometry.kernel_ring(context) > 0 {
                geometry.window()
            } else {
                0
            },
        }
    }

    pub(crate) fn code_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.cells)
            .saturating_mul(self.head_dim)
    }

    pub(crate) fn scale_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.cells)
            .saturating_mul(self.head_dim / GROUP)
            .saturating_mul(2)
    }

    /// The positions a launch may address: the cells of a linear plane, the position range of a
    /// ring.
    pub(crate) fn position_limit(&self) -> usize {
        if self.ring > 0 { MAX_CELLS } else { self.cells }
    }

    fn position_limit_text(&self) -> String {
        let unit = if self.ring > 0 { "positions" } else { "cells" };
        format!("{} {unit}", self.position_limit())
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.rows
            .saturating_mul(self.n_kv_head)
            .saturating_mul(self.head_dim)
            .saturating_mul(4)
    }
}

/// The six data ranges of every append. All are device ranges of this context.
///
/// - `k`, `v`: f32 `[rows][n_kv_head][head_dim]`, 4-byte aligned (k after the norm and the rope).
/// - `k_codes`, `v_codes`: int8 `[n_kv_head][cells][head_dim]`, 4-byte aligned.
/// - `k_scales`, `v_scales`: fp16 `[n_kv_head][cells][head_dim / 32]`, 4-byte aligned.
pub(crate) struct Kv8Data<'b> {
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) k_codes: DeviceRange<'b>,
    pub(crate) k_scales: DeviceRange<'b>,
    pub(crate) v_codes: DeviceRange<'b>,
    pub(crate) v_scales: DeviceRange<'b>,
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("{tag}: {detail}"))
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("{tag} is {value}, above i32::MAX")))
}

/// Checks the geometry rules and converts the integers once, under `tag`, so that no conversion
/// can fail inside the launch closure.
fn check_shape(tag: &str, shape: &Kv8Shape, max_rows: usize) -> Result<Kv8Ints, EngError> {
    if !(1..=max_rows).contains(&shape.rows) {
        return Err(rule(
            tag,
            &format!("rows is {}, not 1 to {max_rows}", shape.rows),
        ));
    }
    if !(1..=MAX_N_KV_HEAD).contains(&shape.n_kv_head) {
        return Err(rule(
            tag,
            &format!("n_kv_head is {}, not 1 to {MAX_N_KV_HEAD}", shape.n_kv_head),
        ));
    }
    if !shape.head_dim.is_multiple_of(GROUP) {
        return Err(rule(
            tag,
            &format!("head_dim is {}, not a multiple of {GROUP}", shape.head_dim),
        ));
    }
    if !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim) {
        return Err(rule(
            tag,
            &format!(
                "head_dim is {}, not {MIN_HEAD_DIM} to {MAX_HEAD_DIM}",
                shape.head_dim
            ),
        ));
    }
    if shape.cells < shape.rows || shape.cells > MAX_CELLS {
        return Err(rule(
            tag,
            &format!(
                "cells is {}, not {rows} to {MAX_CELLS}",
                shape.cells,
                rows = shape.rows
            ),
        ));
    }
    // A ring holds every row of one launch in its own cell; with the layer's window it also keeps
    // the whole window readable beside the rows (`window + rows - 1 <= ring <= cells`).
    let ring_ok = shape.ring == 0
        || if shape.window > 0 {
            crate::family::kv_ring::ring_admits(shape.ring, shape.window, shape.rows, shape.cells)
        } else {
            (shape.rows..=shape.cells).contains(&shape.ring)
        };
    if !ring_ok {
        return Err(rule(
            tag,
            &format!(
                "ring is {} with window {} and {rows} rows, not 0 or {} to cells {}",
                shape.ring,
                shape.window,
                shape.window.max(1).saturating_add(shape.rows) - 1,
                shape.cells,
                rows = shape.rows
            ),
        ));
    }
    Ok(Kv8Ints {
        ring: to_int(tag, shape.ring)?,
        rows: to_int(tag, shape.rows)?,
        n_kv_head: to_int(tag, shape.n_kv_head)?,
        head_dim: to_int(tag, shape.head_dim)?,
        cells: to_int(tag, shape.cells)?,
        code_scale: shape.code_scale as c_int,
    })
}

/// Only valid after [`check_shape`], so the sizes cannot overflow.
fn check_fit(data: &Kv8Data<'_>, shape: &Kv8Shape) -> Result<(), EngError> {
    let (rows, codes, scales) = (shape.row_bytes(), shape.code_bytes(), shape.scale_bytes());
    require_fit("k", &data.k, rows, 4)?;
    require_fit("v", &data.v, rows, 4)?;
    require_fit("k_codes", &data.k_codes, codes, 4)?;
    require_fit("k_scales", &data.k_scales, scales, 4)?;
    require_fit("v_codes", &data.v_codes, codes, 4)?;
    require_fit("v_scales", &data.v_scales, scales, 4)
}

/// Disjointness of the touched extents: the four written ranges (both code arrays, both scale
/// arrays) pairwise and each against the two read ranges; the read ranges may overlap each other.
fn check_apart(data: &Kv8Data<'_>, shape: &Kv8Shape) -> Result<(), EngError> {
    let (rows, codes, scales) = (shape.row_bytes(), shape.code_bytes(), shape.scale_bytes());
    let written = [
        Claim::of("k_codes", &data.k_codes, codes),
        Claim::of("k_scales", &data.k_scales, scales),
        Claim::of("v_codes", &data.v_codes, codes),
        Claim::of("v_scales", &data.v_scales, scales),
    ];
    let read = [Claim::of("k", &data.k, rows), Claim::of("v", &data.v, rows)];
    for (i, claim) in written.iter().enumerate() {
        for other in written[i + 1..].iter().chain(read.iter()) {
            require_apart(claim, other)?;
        }
    }
    Ok(())
}

/// Only valid after [`check_shape`], [`check_fit`] and [`check_apart`].
fn raw_data<'a>(
    context: &CudaContext,
    data: &Kv8Data<'a>,
    ints: Kv8Ints,
) -> Result<Kv8DataRaw<'a>, EngError> {
    Ok(Kv8DataRaw {
        k: context.raw_range(&data.k)?,
        v: context.raw_range(&data.v)?,
        k_codes: context.raw_range(&data.k_codes)?,
        k_scales: context.raw_range(&data.k_scales)?,
        v_codes: context.raw_range(&data.v_codes)?,
        v_scales: context.raw_range(&data.v_scales)?,
        ints,
    })
}

impl CudaContext {
    /// Queues the KV8 decode append of `data` on `stream`: `shape.rows` tokens (1 to 16) of k
    /// and v, quantized to the four planes at cells `*pos .. *pos + rows`. Returns when the
    /// kernel is queued; the planes are valid after the stream drained.
    ///
    /// The device word `*pos` is authoritative. A word outside `0..=cells - rows` makes the
    /// launch write nothing and OR mask 4 into the status word (`StepParams.status`).
    ///
    /// Returns `BadRequest`, before any native call and with the backend unchanged, for a buffer
    /// or stream of another context, a freed buffer, a shape the kernel refuses, a range that is
    /// too short or misaligned, and a written range that overlaps another range of the call.
    pub(crate) fn kv8_append(
        &self,
        stream: &DeviceStream,
        shape: Kv8Shape,
        data: Kv8Data<'_>,
        pos: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_shape("kv8_append", &shape, MAX_DECODE_ROWS)?;
        check_fit(&data, &shape)?;
        check_apart(&data, &shape)?;
        require_fit("pos", &pos, 4, 4)?;
        require_fit("status", &status, 4, 4)?;
        let raw = raw_data(self, &data, ints)?;
        let words = Kv8WordsRaw {
            pos: self.raw_range(&pos)?,
            status: self.raw_range(&status)?,
        };
        // `status` is written (mask 4 on a refused launch), so it must be apart from every other
        // range of the call; `pos` is read only.
        let status_claim = Claim::of("status", &status, 4);
        for other in [
            Claim::of("k", &data.k, shape.row_bytes()),
            Claim::of("v", &data.v, shape.row_bytes()),
            Claim::of("k_codes", &data.k_codes, shape.code_bytes()),
            Claim::of("k_scales", &data.k_scales, shape.scale_bytes()),
            Claim::of("v_codes", &data.v_codes, shape.code_bytes()),
            Claim::of("v_scales", &data.v_scales, shape.scale_bytes()),
            Claim::of("pos", &pos, 4),
        ] {
            require_apart(&status_claim, &other)?;
        }
        self.launch_on(stream, move |raw_stream| {
            kv8_append_launch(raw_stream, raw, words)
        })
    }

    /// Queues the KV8 chunk append of `data` on `stream`: `shape.rows` prefill tokens (1 to
    /// 65,535) of k and v, quantized to the four planes at cells `pos0 .. pos0 + rows`.
    /// Returns when the kernel is queued.
    ///
    /// Returns `BadRequest`, before any native call and with the backend unchanged, for a
    /// `pos0` that does not leave `rows` cells, and every refusal of [`Self::kv8_append`] that
    /// does not concern the device words.
    pub(crate) fn kv8_chunk(
        &self,
        stream: &DeviceStream,
        shape: Kv8Shape,
        data: Kv8Data<'_>,
        pos0: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_shape("kv8_chunk", &shape, MAX_CHUNK_ROWS)?;
        if pos0
            .checked_add(shape.rows)
            .is_none_or(|end| end > shape.position_limit())
        {
            return Err(rule(
                "kv8_chunk",
                &format!(
                    "pos0 {pos0} + rows {} is above the {} of the plane",
                    shape.rows,
                    shape.position_limit_text()
                ),
            ));
        }
        let pos0 = to_int("kv8_chunk", pos0)?;
        check_fit(&data, &shape)?;
        check_apart(&data, &shape)?;
        let raw = raw_data(self, &data, ints)?;
        self.launch_on(stream, move |raw_stream| {
            kv8_chunk_launch(raw_stream, raw, pos0)
        })
    }

    /// Fused Walsh-Hadamard (`D_l * H_D`, `head_dim` in `{128, 256}`) + KV8 decode append:
    /// rotates K and V in registers/shared memory and writes the frozen Int8G32 layout in one launch.
    pub(crate) fn kv8_append_hadamard(
        &self,
        stream: &DeviceStream,
        shape: Kv8Shape,
        data: Kv8Data<'_>,
        pos: DeviceRange<'_>,
        status: DeviceRange<'_>,
        sign_seed: u64,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_shape("kv8_append_hadamard", &shape, MAX_DECODE_ROWS)?;
        if sign_seed != u64::MAX && shape.head_dim != 128 && shape.head_dim != 256 {
            return Err(rule(
                "kv8_append_hadamard",
                &format!("head_dim {} is not 128 or 256", shape.head_dim),
            ));
        }
        check_fit(&data, &shape)?;
        check_apart(&data, &shape)?;
        require_fit("pos", &pos, 4, 4)?;
        require_fit("status", &status, 4, 4)?;
        let raw = raw_data(self, &data, ints)?;
        let words = Kv8WordsRaw {
            pos: self.raw_range(&pos)?,
            status: self.raw_range(&status)?,
        };
        let status_claim = Claim::of("status", &status, 4);
        for other in [
            Claim::of("k", &data.k, shape.row_bytes()),
            Claim::of("v", &data.v, shape.row_bytes()),
            Claim::of("k_codes", &data.k_codes, shape.code_bytes()),
            Claim::of("k_scales", &data.k_scales, shape.scale_bytes()),
            Claim::of("v_codes", &data.v_codes, shape.code_bytes()),
            Claim::of("v_scales", &data.v_scales, shape.scale_bytes()),
            Claim::of("pos", &pos, 4),
        ] {
            require_apart(&status_claim, &other)?;
        }
        self.launch_on(stream, move |raw_stream| {
            kv8_append_hadamard_launch(raw_stream, raw, words, sign_seed)
        })
    }

    /// Fused Walsh-Hadamard (`D_l * H_D`, `head_dim` in `{128, 256}`) + KV8 prefill chunk append:
    /// rotates K and V in registers/shared memory and writes the frozen Int8G32 layout in one launch.
    pub(crate) fn kv8_chunk_hadamard(
        &self,
        stream: &DeviceStream,
        shape: Kv8Shape,
        data: Kv8Data<'_>,
        pos0: usize,
        sign_seed: u64,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_shape("kv8_chunk_hadamard", &shape, MAX_CHUNK_ROWS)?;
        if sign_seed != u64::MAX && shape.head_dim != 128 && shape.head_dim != 256 {
            return Err(rule(
                "kv8_chunk_hadamard",
                &format!("head_dim {} is not 128 or 256", shape.head_dim),
            ));
        }
        if pos0
            .checked_add(shape.rows)
            .is_none_or(|end| end > shape.position_limit())
        {
            return Err(rule(
                "kv8_chunk_hadamard",
                &format!(
                    "pos0 {pos0} + rows {} is above the {} of the plane",
                    shape.rows,
                    shape.position_limit_text()
                ),
            ));
        }
        let pos0 = to_int("kv8_chunk_hadamard", pos0)?;
        check_fit(&data, &shape)?;
        check_apart(&data, &shape)?;
        let raw = raw_data(self, &data, ints)?;
        self.launch_on(stream, move |raw_stream| {
            kv8_chunk_hadamard_launch(raw_stream, raw, pos0, sign_seed)
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
