//! The in-house dequantizing prefill GEMM over native quant blocks: [`CudaContext::gemm_dq_q5k`]
//! queues one launch of `gemm_dq.cu`'s Q5_K instance and returns after queuing it. The kernel
//! decodes the file's own 176-byte Q5_K blocks into shared memory tile by tile. It multiplies them
//! against an f16 activation with f32 accumulation: no repack, no f16 weight copy, no vendored
//! code. The per-type decoder lives in `native/prefill/gemm_dq_decoders.cuh`. A new quant type adds
//! a decoder and one launch entry there, not a kernel.
//!
//! Every refusal is a `BadRequest` and happens before any native call. `k` must be a positive
//! multiple of 256 (the Q5_K block), and `rows` and `ncols` must be positive. `w`/`x`/`y` must hold
//! exactly the byte counts of the call. They must be aligned: w to 16 (the uint4 staging loads), y
//! to 4, and x to 2. `y` overlaps neither `w` nor `x`. A refused call changes nothing.

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::prefill::gemm_dq::{
    DqKGeometry, GEMM_DQ_Q4K, GEMM_DQ_Q6K, GemmDqCodebookRaw, GemmDqKRaw, GemmDqLayout,
    GemmDqQ3kRaw, GemmDqQ5kRaw, GemmDqQ40Raw, gemm_dq_codebook_launch, gemm_dq_k_launch,
    gemm_dq_q3k_launch, gemm_dq_q5k_launch, gemm_dq_q40_launch,
};
use crate::kernels::cuda::resident::matvec_q::QuantType;

/// The family-neutral call for [`CudaContext::gemm_dq`]: the same fields as every
/// per-type call, because the per-type entries differ only in which block decoder the
/// launch picks.
#[derive(Clone)]
pub(crate) struct GemmDqTypedCall<'b> {
    pub(crate) w: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) ncols: usize,
    /// 0 keeps x row-major by k. Otherwise x holds token rows `[ncols][x_col_stride]`.
    pub(crate) x_col_stride: usize,
    /// 0 keeps y row-major by rows. Otherwise y holds token rows `[ncols][y_col_stride]`.
    pub(crate) y_col_stride: usize,
    /// x holds f32 values instead of f16 (the prefill norm-pack buffers).
    pub(crate) x_f32: bool,
}

/// One Q5_K dequantizing GEMM: `y[r][n] = sum_k dequant(w)[r][k] * x[k][n]`, with `w` the
/// native blocks `[rows][k / 256]`, `x` f16 row-major by `k`, `y` f32 row-major by `rows`.
#[derive(Clone)]
pub(crate) struct GemmDqQ5kCall<'b> {
    pub(crate) w: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) ncols: usize,
    /// 0 keeps x row-major by k. Otherwise x holds token rows `[ncols][x_col_stride]`.
    pub(crate) x_col_stride: usize,
    /// 0 keeps y row-major by rows. Otherwise y holds token rows `[ncols][y_col_stride]`.
    pub(crate) y_col_stride: usize,
    /// x holds f32 values instead of f16 (the prefill norm-pack buffers).
    pub(crate) x_f32: bool,
}

/// The same GEMM over Q3_K blocks: `w` is `[rows][k / 256]` blocks of 110 bytes.
#[derive(Clone)]
pub(crate) struct GemmDqQ3kCall<'b> {
    pub(crate) w: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) ncols: usize,
    /// 0 keeps x row-major by k. Otherwise x holds token rows `[ncols][x_col_stride]`.
    pub(crate) x_col_stride: usize,
    /// 0 keeps y row-major by rows. Otherwise y holds token rows `[ncols][y_col_stride]`.
    pub(crate) y_col_stride: usize,
    /// x holds f32 values instead of f16 (the prefill norm-pack buffers).
    pub(crate) x_f32: bool,
}

/// The same GEMM over Q4_0 blocks: `w` is `[rows][k / 32]` blocks of 18 bytes.
#[derive(Clone)]
pub(crate) struct GemmDqQ40Call<'b> {
    pub(crate) w: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) ncols: usize,
    /// 0 keeps x row-major by k. Otherwise x holds token rows `[ncols][x_col_stride]`.
    pub(crate) x_col_stride: usize,
    /// 0 keeps y row-major by rows. Otherwise y holds token rows `[ncols][y_col_stride]`.
    pub(crate) y_col_stride: usize,
    /// x holds f32 values instead of f16 (the prefill norm-pack buffers).
    pub(crate) x_f32: bool,
}

/// The activation and output spans for either layout. Row-major packs the full logical rectangle.
/// Token rows need the last column's full stride head plus its tail.
pub(in crate::kernels::cuda::prefill) fn gemm_dq_layout_spans(
    k: usize,
    rows: usize,
    ncols: usize,
    x_col_stride: usize,
    y_col_stride: usize,
    x_f32: bool,
) -> Option<(usize, usize)> {
    let cap = i32::MAX as usize;
    let x_unit = if x_f32 { 4 } else { 2 };
    let need_x = if x_col_stride == 0 {
        k.checked_mul(ncols)?.checked_mul(x_unit)?
    } else if x_col_stride < k || ncols > cap / x_col_stride {
        return None;
    } else {
        (ncols - 1)
            .checked_mul(x_col_stride)?
            .checked_add(k)?
            .checked_mul(x_unit)?
    };
    let need_y = if y_col_stride == 0 {
        rows.checked_mul(ncols)?.checked_mul(4)?
    } else if y_col_stride < rows || ncols > cap / y_col_stride {
        return None;
    } else {
        (ncols - 1)
            .checked_mul(y_col_stride)?
            .checked_add(rows)?
            .checked_mul(4)?
    };
    Some((need_x, need_y))
}

impl CudaContext {
    /// The one family-neutral dispatch for the in-house dequantizing GEMM. `quant` picks the block
    /// decoder, and the field checks are the per-type entries' own. A family plan wires this call
    /// instead of copying a per-type match. A type without an in-house arm is a `BadRequest`
    /// before any native call.
    pub(crate) fn gemm_dq(
        &self,
        stream: &DeviceStream,
        quant: QuantType,
        call: GemmDqTypedCall<'_>,
    ) -> Result<(), EngError> {
        // Q4_K and Q6_K ride the geometry-parameterised entry: their blocks differ from each
        // other's only in size and decoder.
        match quant {
            QuantType::Q4K => return self.gemm_dq_k(stream, call, GEMM_DQ_Q4K),
            QuantType::Q6K => return self.gemm_dq_k(stream, call, GEMM_DQ_Q6K),
            _ => {}
        }
        let GemmDqTypedCall {
            w,
            x,
            y,
            k,
            rows,
            ncols,
            x_col_stride,
            y_col_stride,
            x_f32,
        } = call;
        match quant {
            QuantType::Q5K => self.gemm_dq_q5k(
                stream,
                GemmDqQ5kCall {
                    w,
                    x,
                    y,
                    k,
                    rows,
                    ncols,
                    x_col_stride,
                    y_col_stride,
                    x_f32,
                },
            ),
            QuantType::Q40 => self.gemm_dq_q40(
                stream,
                GemmDqQ40Call {
                    w,
                    x,
                    y,
                    k,
                    rows,
                    ncols,
                    x_col_stride,
                    y_col_stride,
                    x_f32,
                },
            ),
            QuantType::Q3K => self.gemm_dq_q3k(
                stream,
                GemmDqQ3kCall {
                    w,
                    x,
                    y,
                    k,
                    rows,
                    ncols,
                    x_col_stride,
                    y_col_stride,
                    x_f32,
                },
            ),
            QuantType::Q50 | QuantType::Q80 => self.gemm_dq_codebook(
                stream,
                quant,
                GemmDqTypedCall {
                    w,
                    x,
                    y,
                    k,
                    rows,
                    ncols,
                    x_col_stride,
                    y_col_stride,
                    x_f32,
                },
            ),
            ty if ty.is_codebook() => self.gemm_dq_codebook(
                stream,
                ty,
                GemmDqTypedCall {
                    w,
                    x,
                    y,
                    k,
                    rows,
                    ncols,
                    x_col_stride,
                    y_col_stride,
                    x_f32,
                },
            ),
            QuantType::Iq4Xs
            | QuantType::Iq4Nl
            | QuantType::Iq2S
            | QuantType::Iq3Xxs
            | QuantType::Iq2Xxs
            | QuantType::Q20
            | QuantType::Iq2Xs
            | QuantType::Iq3S
            | QuantType::Q2K
            | QuantType::Iq1S
            | QuantType::Iq1M
            | QuantType::Mxfp4 => unreachable!("covered by is_codebook"),
            QuantType::Q4K | QuantType::Q6K => unreachable!("returns at the geometry dispatch"),
        }
    }

    /// The dequantizing GEMM over the codebook types: the decode matvec's window decoders behind
    /// the same tile kernel. Checks mirror the per-type entries. `k` is a positive multiple of the
    /// block size and of 64, and rows and columns are above zero. Byte counts are exact, with
    /// 2-byte `w`/`x` and 4-byte `y` alignment. `y` is apart from `w` and `x`.
    pub(crate) fn gemm_dq_codebook(
        &self,
        stream: &DeviceStream,
        ty: QuantType,
        call: GemmDqTypedCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (w_raw, x_raw, y_raw) = (
            self.raw_range(&call.w)?,
            self.raw_range(&call.x)?,
            self.raw_range(&call.y)?,
        );
        let unit = ty.block_size().max(64);
        if !(ty.is_codebook() || matches!(ty, QuantType::Q50 | QuantType::Q80 | QuantType::Q6K))
            || call.k == 0
            || !call.k.is_multiple_of(unit)
        {
            return Err(EngError::BadRequest(format!(
                "the {ty:?} dequantizing GEMM needs k as a positive multiple of {unit}, got {}",
                call.k
            )));
        }
        if call.rows == 0 || call.ncols == 0 {
            return Err(EngError::BadRequest(format!(
                "the {ty:?} dequantizing GEMM needs rows and columns above zero"
            )));
        }
        let need_w = ty.weight_bytes(call.rows, call.k).ok_or_else(|| {
            EngError::BadRequest(format!("the {ty:?} GEMM weight size overflows"))
        })?;
        let (need_x, need_y) = gemm_dq_layout_spans(
            call.k,
            call.rows,
            call.ncols,
            call.x_col_stride,
            call.y_col_stride,
            call.x_f32,
        )
        .ok_or_else(|| {
            EngError::BadRequest(format!(
                "the {ty:?} GEMM size overflows for the layout strides"
            ))
        })?;
        require_fit("w", &call.w, need_w, 2)?;
        require_fit("x", &call.x, need_x, if call.x_f32 { 4 } else { 2 })?;
        require_fit("y", &call.y, need_y, 4)?;
        let written = Claim::of("y", &call.y, need_y);
        require_apart(&written, &Claim::of("w", &call.w, need_w))?;
        require_apart(&written, &Claim::of("x", &call.x, need_x))?;
        self.launch_on(stream, |stream_raw| {
            gemm_dq_codebook_launch(
                stream_raw,
                &GemmDqCodebookRaw {
                    ty,
                    w: w_raw,
                    x: x_raw,
                    y: y_raw,
                    k: call.k,
                    rows: call.rows,
                    ncols: call.ncols,
                    layout: GemmDqLayout {
                        x_col_stride: call.x_col_stride,
                        y_col_stride: call.y_col_stride,
                        x_f32: call.x_f32,
                    },
                },
            )
        })
    }

    pub(crate) fn gemm_dq_q5k(
        &self,
        stream: &DeviceStream,
        call: GemmDqQ5kCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_gemm_dq_q5k(&call)?;
        self.launch_on(stream, |stream_raw| gemm_dq_q5k_launch(stream_raw, &raw))
    }

    /// The dequantizing GEMM for the K-quant types behind the geometry-parameterised entry
    /// (Q4_K, Q6_K): the contract of [`Self::gemm_dq_q5k`] with the block size of the type.
    fn gemm_dq_k(
        &self,
        stream: &DeviceStream,
        call: GemmDqTypedCall<'_>,
        geometry: DqKGeometry,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_gemm_dq_k(&call, geometry)?;
        self.launch_on(stream, |stream_raw| gemm_dq_k_launch(stream_raw, &raw))
    }

    pub(crate) fn gemm_dq_q3k(
        &self,
        stream: &DeviceStream,
        call: GemmDqQ3kCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (w_raw, x_raw, y_raw) = (
            self.raw_range(&call.w)?,
            self.raw_range(&call.x)?,
            self.raw_range(&call.y)?,
        );
        if call.k == 0 || !call.k.is_multiple_of(256) {
            return Err(EngError::BadRequest(format!(
                "the Q3_K dequantizing GEMM needs k as a positive multiple of 256, got {}",
                call.k
            )));
        }
        if call.rows == 0 || call.ncols == 0 {
            return Err(EngError::BadRequest(
                "the Q3_K dequantizing GEMM needs rows and columns above zero".to_owned(),
            ));
        }
        let blocks = call.rows.checked_mul(call.k / 256).ok_or_else(|| {
            EngError::BadRequest("the Q3_K GEMM weight size overflows".to_owned())
        })?;
        let need_w = blocks.checked_mul(110).ok_or_else(|| {
            EngError::BadRequest("the Q3_K GEMM weight size overflows".to_owned())
        })?;
        let (need_x, need_y) = gemm_dq_layout_spans(
            call.k,
            call.rows,
            call.ncols,
            call.x_col_stride,
            call.y_col_stride,
            call.x_f32,
        )
        .ok_or_else(|| {
            EngError::BadRequest("the Q3_K GEMM size overflows for the layout strides".to_owned())
        })?;
        require_fit("w", &call.w, need_w, 2)?;
        require_fit("x", &call.x, need_x, if call.x_f32 { 4 } else { 2 })?;
        require_fit("y", &call.y, need_y, 4)?;
        let written = Claim::of("y", &call.y, need_y);
        require_apart(&written, &Claim::of("w", &call.w, need_w))?;
        require_apart(&written, &Claim::of("x", &call.x, need_x))?;
        self.launch_on(stream, |stream_raw| {
            gemm_dq_q3k_launch(
                stream_raw,
                &GemmDqQ3kRaw {
                    w: w_raw,
                    x: x_raw,
                    y: y_raw,
                    k: call.k,
                    rows: call.rows,
                    ncols: call.ncols,
                    layout: GemmDqLayout {
                        x_col_stride: call.x_col_stride,
                        y_col_stride: call.y_col_stride,
                        x_f32: call.x_f32,
                    },
                },
            )
        })
    }

    pub(crate) fn gemm_dq_q40(
        &self,
        stream: &DeviceStream,
        call: GemmDqQ40Call<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (w_raw, x_raw, y_raw) = (
            self.raw_range(&call.w)?,
            self.raw_range(&call.x)?,
            self.raw_range(&call.y)?,
        );
        if call.k == 0 || !call.k.is_multiple_of(64) {
            return Err(EngError::BadRequest(format!(
                "the Q4_0 dequantizing GEMM needs k as a positive multiple of 64, got {}",
                call.k
            )));
        }
        if call.rows == 0 || call.ncols == 0 {
            return Err(EngError::BadRequest(
                "the Q4_0 dequantizing GEMM needs rows and columns above zero".to_owned(),
            ));
        }
        let blocks = call.rows.checked_mul(call.k / 32).ok_or_else(|| {
            EngError::BadRequest("the Q4_0 GEMM weight size overflows".to_owned())
        })?;
        let need_w = blocks.checked_mul(18).ok_or_else(|| {
            EngError::BadRequest("the Q4_0 GEMM weight size overflows".to_owned())
        })?;
        let (need_x, need_y) = gemm_dq_layout_spans(
            call.k,
            call.rows,
            call.ncols,
            call.x_col_stride,
            call.y_col_stride,
            call.x_f32,
        )
        .ok_or_else(|| {
            EngError::BadRequest("the Q4_0 GEMM size overflows for the layout strides".to_owned())
        })?;
        require_fit("w", &call.w, need_w, 2)?;
        require_fit("x", &call.x, need_x, if call.x_f32 { 4 } else { 2 })?;
        require_fit("y", &call.y, need_y, 4)?;
        let written = Claim::of("y", &call.y, need_y);
        require_apart(&written, &Claim::of("w", &call.w, need_w))?;
        require_apart(&written, &Claim::of("x", &call.x, need_x))?;
        self.launch_on(stream, |stream_raw| {
            gemm_dq_q40_launch(
                stream_raw,
                &GemmDqQ40Raw {
                    w: w_raw,
                    x: x_raw,
                    y: y_raw,
                    k: call.k,
                    rows: call.rows,
                    ncols: call.ncols,
                    layout: GemmDqLayout {
                        x_col_stride: call.x_col_stride,
                        y_col_stride: call.y_col_stride,
                        x_f32: call.x_f32,
                    },
                },
            )
        })
    }

    fn plan_gemm_dq_q5k<'b>(&self, call: &GemmDqQ5kCall<'b>) -> Result<GemmDqQ5kRaw<'b>, EngError> {
        let (w_raw, x_raw, y_raw) = (
            self.raw_range(&call.w)?,
            self.raw_range(&call.x)?,
            self.raw_range(&call.y)?,
        );
        if call.k == 0 || !call.k.is_multiple_of(256) {
            return Err(EngError::BadRequest(format!(
                "the Q5_K dequantizing GEMM needs k as a positive multiple of 256, got {}",
                call.k
            )));
        }
        if call.rows == 0 || call.ncols == 0 {
            return Err(EngError::BadRequest(
                "the Q5_K dequantizing GEMM needs rows and columns above zero".to_owned(),
            ));
        }
        let blocks = call.rows.checked_mul(call.k / 256).ok_or_else(|| {
            EngError::BadRequest("the Q5_K GEMM weight size overflows".to_owned())
        })?;
        let need_w = blocks.checked_mul(176).ok_or_else(|| {
            EngError::BadRequest("the Q5_K GEMM weight size overflows".to_owned())
        })?;
        let (need_x, need_y) = gemm_dq_layout_spans(
            call.k,
            call.rows,
            call.ncols,
            call.x_col_stride,
            call.y_col_stride,
            call.x_f32,
        )
        .ok_or_else(|| {
            EngError::BadRequest("the Q5_K GEMM size overflows for the layout strides".to_owned())
        })?;
        require_fit("w", &call.w, need_w, 16)?;
        require_fit("x", &call.x, need_x, if call.x_f32 { 4 } else { 2 })?;
        require_fit("y", &call.y, need_y, 4)?;
        let written = Claim::of("y", &call.y, need_y);
        require_apart(&written, &Claim::of("w", &call.w, need_w))?;
        require_apart(&written, &Claim::of("x", &call.x, need_x))?;
        Ok(GemmDqQ5kRaw {
            w: w_raw,
            x: x_raw,
            y: y_raw,
            k: call.k,
            rows: call.rows,
            ncols: call.ncols,
            layout: GemmDqLayout {
                x_col_stride: call.x_col_stride,
                y_col_stride: call.y_col_stride,
                x_f32: call.x_f32,
            },
        })
    }

    /// [`Self::plan_gemm_dq_q5k`] for a [`DqKGeometry`] type, with its block size.
    fn plan_gemm_dq_k<'b>(
        &self,
        call: &GemmDqTypedCall<'b>,
        geometry: DqKGeometry,
    ) -> Result<GemmDqKRaw<'b>, EngError> {
        let (w_raw, x_raw, y_raw) = (
            self.raw_range(&call.w)?,
            self.raw_range(&call.x)?,
            self.raw_range(&call.y)?,
        );
        let name = geometry.name;
        if call.k == 0 || !call.k.is_multiple_of(256) {
            return Err(EngError::BadRequest(format!(
                "the {name} dequantizing GEMM needs k as a positive multiple of 256, got {}",
                call.k
            )));
        }
        if call.rows == 0 || call.ncols == 0 {
            return Err(EngError::BadRequest(format!(
                "the {name} dequantizing GEMM needs rows and columns above zero"
            )));
        }
        let blocks = call.rows.checked_mul(call.k / 256).ok_or_else(|| {
            EngError::BadRequest(format!("the {name} GEMM weight size overflows"))
        })?;
        let need_w = blocks.checked_mul(geometry.block_bytes).ok_or_else(|| {
            EngError::BadRequest(format!("the {name} GEMM weight size overflows"))
        })?;
        let (need_x, need_y) = gemm_dq_layout_spans(
            call.k,
            call.rows,
            call.ncols,
            call.x_col_stride,
            call.y_col_stride,
            call.x_f32,
        )
        .ok_or_else(|| {
            EngError::BadRequest(format!(
                "the {name} GEMM size overflows for the layout strides"
            ))
        })?;
        require_fit("w", &call.w, need_w, geometry.w_align)?;
        require_fit("x", &call.x, need_x, if call.x_f32 { 4 } else { 2 })?;
        require_fit("y", &call.y, need_y, 4)?;
        let written = Claim::of("y", &call.y, need_y);
        require_apart(&written, &Claim::of("w", &call.w, need_w))?;
        require_apart(&written, &Claim::of("x", &call.x, need_x))?;
        Ok(GemmDqKRaw {
            w: w_raw,
            x: x_raw,
            y: y_raw,
            k: call.k,
            rows: call.rows,
            ncols: call.ncols,
            layout: GemmDqLayout {
                x_col_stride: call.x_col_stride,
                y_col_stride: call.y_col_stride,
                x_f32: call.x_f32,
            },
            geometry,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests;
