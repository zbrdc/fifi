//! Zero-copy Metal↔ANE `IOSurface` FP16 pack/unpack kernels.

use crate::EngError;

use super::super::DeviceRange;
use super::super::context::Grid;
use super::super::frame::Frame;
use super::{RANGE_ALIGN, overlaps, require_range};

const SOURCE: &str = include_str!("../native/ane_io.metal");
const KERNEL_PACK: &str = "ane_pack_f32_to_f16";
const KERNEL_UNPACK: &str = "ane_unpack_f16_to_f32";

#[derive(Clone, Copy)]
pub(crate) struct AneIoShape {
    pub(crate) rows: usize,
    pub(crate) channels: usize,
    pub(crate) spatial: usize,
    pub(crate) ld_row: usize,
}

fn pack_params(shape: AneIoShape, accumulate: bool) -> [u8; 32] {
    let mut out = [0u8; 32];
    let words = [
        shape.rows as u32,
        shape.channels as u32,
        shape.spatial as u32,
        shape.ld_row as u32,
        u32::from(accumulate),
        0u32,
        0u32,
        0u32,
    ];
    for (slot, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *slot = word.to_le_bytes();
    }
    out
}

fn validate_shape(shape: AneIoShape) -> Result<(usize, usize), EngError> {
    if shape.rows == 0
        || shape.channels == 0
        || shape.spatial < shape.rows
        || shape.ld_row < shape.channels
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal ANE IO shape: rows={} channels={} spatial={} ld_row={}",
            shape.rows, shape.channels, shape.spatial, shape.ld_row
        )));
    }
    let f32_bytes = (shape.rows - 1)
        .checked_mul(shape.ld_row)
        .and_then(|v| v.checked_add(shape.channels))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::BadRequest("Metal ANE IO f32 byte size overflows".to_owned()))?;
    let f16_bytes = shape
        .channels
        .checked_mul(shape.spatial)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| EngError::BadRequest("Metal ANE IO f16 byte size overflows".to_owned()))?;
    Ok((f32_bytes, f16_bytes))
}

impl Frame {
    /// Packs Metal row-major f32 `[rows, channels]` into an ANE channel-major FP16
    /// `[channels, spatial]` shared `IOSurface` buffer (zero-padding `rows..spatial`).
    pub(crate) fn ane_pack_f32_to_f16(
        &mut self,
        src_f32: DeviceRange<'_>,
        dst_f16: DeviceRange<'_>,
        shape: AneIoShape,
    ) -> Result<(), EngError> {
        let (f32_bytes, f16_bytes) = validate_shape(shape)?;
        let shared = self.shared();
        require_range(shared, "src_f32", &src_f32, f32_bytes, RANGE_ALIGN)?;
        require_range(shared, "dst_f16", &dst_f16, f16_bytes, RANGE_ALIGN)?;
        if overlaps(&src_f32, &dst_f16) {
            return Err(EngError::BadRequest(
                "ane_pack_f32_to_f16 dst overlaps src".to_owned(),
            ));
        }
        let kernel = shared.kernel(KERNEL_PACK, SOURCE)?;
        let tx = 32usize.min(shape.spatial.next_multiple_of(8));
        let ty = 8usize;
        let grid: Grid = [
            shape.spatial.div_ceil(tx) * tx,
            shape.channels.div_ceil(ty) * ty,
            1,
        ];
        self.encode(
            &kernel,
            &[src_f32.binding(), dst_f16.binding()],
            &pack_params(shape, false),
            grid,
            [tx, ty, 1],
            1,
        )
    }

    /// Unpacks an ANE channel-major FP16 `[channels, spatial]` shared `IOSurface` buffer into
    /// Metal row-major f32 `[rows, channels]`, optionally accumulating (`+=`) into `dst_f32`.
    pub(crate) fn ane_unpack_f16_to_f32(
        &mut self,
        src_f16: DeviceRange<'_>,
        dst_f32: DeviceRange<'_>,
        shape: AneIoShape,
        accumulate: bool,
    ) -> Result<(), EngError> {
        let (f32_bytes, f16_bytes) = validate_shape(shape)?;
        let shared = self.shared();
        require_range(shared, "src_f16", &src_f16, f16_bytes, RANGE_ALIGN)?;
        require_range(shared, "dst_f32", &dst_f32, f32_bytes, RANGE_ALIGN)?;
        if overlaps(&src_f16, &dst_f32) {
            return Err(EngError::BadRequest(
                "ane_unpack_f16_to_f32 dst overlaps src".to_owned(),
            ));
        }
        let kernel = shared.kernel(KERNEL_UNPACK, SOURCE)?;
        let tx = 32usize;
        let ty = 8usize.min(shape.rows.next_multiple_of(2));
        let grid: Grid = [
            shape.channels.div_ceil(tx) * tx,
            shape.rows.div_ceil(ty) * ty,
            1,
        ];
        self.encode(
            &kernel,
            &[src_f16.binding(), dst_f32.binding()],
            &pack_params(shape, accumulate),
            grid,
            [tx, ty, 1],
            1,
        )
    }
}
