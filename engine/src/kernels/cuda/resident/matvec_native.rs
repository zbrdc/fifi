//! A native quantized weight applied to a run of q8_1 activation rows.
//!
//! The matvec launch takes at most eight activation columns. This entry takes any row count: it
//! splits the run into groups of eight and queues one launch per group. Thus a caller with a chunk
//! of `m` rows (a prefill piece) and a caller with one row (decode) use the same call. The entry
//! assembles the weight's type, shape and byte range from the [`NativeWeight`] itself, which every
//! user of the matvec otherwise repeats at its call site.

use crate::EngError;
use crate::kernels::cuda::NativeWeight;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::resident::{
    matvec_q::MatvecCall,
    quantize_q8_1::{QuantizeCall, q8_1_bytes},
};

/// Activation columns one matvec launch takes.
pub(crate) const MATVEC_COLUMNS: usize = 8;

const F32: usize = size_of::<f32>();

impl CudaContext {
    /// Check both launches and scratch/weight separation before a native one-row projection.
    pub(crate) fn validate_native_projection(
        &self,
        weight: &NativeWeight,
        input: DeviceRange<'_>,
        scratch: DeviceRange<'_>,
        output: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let _lease = weight.acquire_active_vmm_lease()?;
        let w = weight.active_range(_lease.as_ref())?;
        let k = weight.k();
        self.plan_quantize(&QuantizeCall {
            x: input,
            y: scratch,
            k,
            ncols: 1,
        })?;
        self.plan_matvec(&MatvecCall {
            ty: weight.quant(),
            w,
            x_q8: scratch,
            y: output,
            k,
            rows: weight.n_rows(),
            ncols: 1,
        })?;
        let bytes = q8_1_bytes(k, 1).ok_or_else(|| overflow("a q8_1 row"))?;
        let output_bytes = weight
            .n_rows()
            .checked_mul(F32)
            .ok_or_else(|| overflow("output"))?;
        require_apart(
            &Claim::of("scratch", &scratch, bytes),
            &Claim::of("w", &w, w.bytes()),
        )?;
        require_apart(
            &Claim::of("y", &output, output_bytes),
            &Claim::of("w", &w, w.bytes()),
        )?;
        Ok(())
    }

    /// `ncols` rows of `x_q8` (each a q8_1 row of `weight.k()` values, back to back) through
    /// `weight` into `y`, `rows` floats per activation row.
    pub(crate) fn matvec_native(
        &self,
        stream: &DeviceStream,
        weight: &NativeWeight,
        x_q8: DeviceRange<'_>,
        y: DeviceRange<'_>,
        ncols: usize,
    ) -> Result<(), EngError> {
        self.matvec_native_inner(stream, weight, x_q8, y, ncols, false)
    }

    /// Column-invariant [`Self::matvec_native`]: routes through [`Self::matvec_q_invariant`]
    /// so each column is bit-identical to a 1-column launch. The entry batches up to 16 columns in
    /// one launch on Q4_K, Q5_0, Q6_K and Q8_0.
    pub(crate) fn matvec_native_invariant(
        &self,
        stream: &DeviceStream,
        weight: &NativeWeight,
        x_q8: DeviceRange<'_>,
        y: DeviceRange<'_>,
        ncols: usize,
    ) -> Result<(), EngError> {
        self.matvec_native_inner(stream, weight, x_q8, y, ncols, true)
    }

    /// Column-invariant quantized matvec over any [`NativeBlocks`] owner (for example a borrowed
    /// resident dense projection weight).
    pub(crate) fn matvec_blocks_invariant<W: crate::kernels::cuda::NativeBlocks + ?Sized>(
        &self,
        stream: &DeviceStream,
        weight: &W,
        x_q8: DeviceRange<'_>,
        y: DeviceRange<'_>,
        ncols: usize,
    ) -> Result<(), EngError> {
        let (quant, k, rows) = (weight.quant(), weight.k(), weight.n_rows());
        let w_bytes = quant
            .weight_bytes(rows, k)
            .ok_or_else(|| overflow("native block weight"))?;
        let w = weight.buffer().range(weight.offset(), w_bytes)?;
        let mut launched = false;
        self.matvec_range_inner(
            stream,
            quant,
            (k, rows),
            w,
            x_q8,
            y,
            ncols,
            true,
            &mut launched,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_range_inner(
        &self,
        stream: &DeviceStream,
        quant: crate::kernels::cuda::resident::matvec_q::QuantType,
        (k, rows): (usize, usize),
        w: DeviceRange<'_>,
        x_q8: DeviceRange<'_>,
        y: DeviceRange<'_>,
        ncols: usize,
        invariant: bool,
        launched_any: &mut bool,
    ) -> Result<(), EngError> {
        use crate::kernels::cuda::resident::matvec_q::QuantType;
        let row_bytes = q8_1_bytes(k, 1).ok_or_else(|| overflow("a q8_1 row"))?;
        if ncols == 0 {
            return Ok(());
        }
        // Validate the caller's complete ranges before splitting; rebuilding a chunk from
        // its backing buffer must not enlarge the caller's authorized subrange.
        let x_bytes = row_bytes
            .checked_mul(ncols)
            .ok_or_else(|| overflow("q8_1 activations"))?;
        let y_bytes = rows
            .checked_mul(F32)
            .and_then(|n| n.checked_mul(ncols))
            .ok_or_else(|| overflow("output"))?;
        require_fit("x_q8", &x_q8, x_bytes, 4)?;
        require_fit("y", &y, y_bytes, 4)?;
        let output = Claim::of("y", &y, y_bytes);
        require_apart(&output, &Claim::of("x_q8", &x_q8, x_bytes))?;
        require_apart(&output, &Claim::of("w", &w, w.bytes()))?;
        let chunk = if invariant
            && matches!(
                quant,
                QuantType::Q4K | QuantType::Q50 | QuantType::Q6K | QuantType::Q80
            ) {
            16
        } else {
            MATVEC_COLUMNS
        };
        for first in (0..ncols).step_by(chunk) {
            let n = chunk.min(ncols - first);
            let call = MatvecCall {
                ty: quant,
                w,
                x_q8: x_q8
                    .buffer()
                    .range(x_q8.offset() + first * row_bytes, n * row_bytes)?,
                y: y.buffer()
                    .range(y.offset() + first * rows * F32, n * rows * F32)?,
                k,
                rows,
                ncols: n,
            };
            if invariant {
                self.matvec_q_invariant(stream, call)?;
            } else {
                self.matvec_q(stream, call)?;
            }
            *launched_any = true;
        }
        Ok(())
    }

    fn matvec_native_inner(
        &self,
        stream: &DeviceStream,
        weight: &NativeWeight,
        x_q8: DeviceRange<'_>,
        y: DeviceRange<'_>,
        ncols: usize,
        invariant: bool,
    ) -> Result<(), EngError> {
        let (k, rows) = (weight.k(), weight.n_rows());
        if ncols == 0 {
            return Ok(());
        }
        let w_lease = weight.acquire_active_vmm_lease()?;
        let mut launched_any = false;
        let run_res = (|| -> Result<(), EngError> {
            let w = weight.active_range(w_lease.as_ref())?;
            self.matvec_range_inner(
                stream,
                weight.quant(),
                (k, rows),
                w,
                x_q8,
                y,
                ncols,
                invariant,
                &mut launched_any,
            )
        })();
        let fence_res = if launched_any {
            weight.finish_vmm_lease(self, stream, w_lease)
        } else {
            drop(w_lease);
            Ok(())
        };
        run_res?;
        fence_res
    }
}

fn overflow(what: &str) -> EngError {
    EngError::BadRequest(format!("matvec_native: the size of {what} overflows"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cuda::resident::matvec_q::QuantType;

    #[test]
    #[ignore = "requires an admitted CUDA device"]
    fn native_matvec_rejects_short_subranges_of_larger_buffers() {
        let ctx = CudaContext::new().unwrap();
        let stream = ctx.stream().unwrap();
        let quant = QuantType::Q80;
        let weight_bytes = quant.weight_bytes(4, 32).unwrap();
        let w = ctx.allocate(weight_bytes).unwrap();
        w.write_at(&stream, 0, &vec![0; weight_bytes]).unwrap();
        let weight = NativeWeight::from_buffer(w, quant, 32, 4, None).unwrap();
        let q8_bytes = q8_1_bytes(32, 1).unwrap();
        let x = ctx.allocate(q8_bytes).unwrap();
        x.write_at(&stream, 0, &vec![0; q8_bytes]).unwrap();
        let y = ctx.allocate(16).unwrap();
        y.write_at(&stream, 0, &[0; 16]).unwrap();
        ctx.matvec_native(
            &stream,
            &weight,
            x.range(0, q8_bytes).unwrap(),
            y.range(0, 16).unwrap(),
            1,
        )
        .expect("full ranges must succeed");
        stream.synchronize().unwrap();
        let short_x = ctx.matvec_native(
            &stream,
            &weight,
            x.range(0, 4).unwrap(),
            y.range(0, 16).unwrap(),
            1,
        );
        let short_y = ctx.matvec_native(
            &stream,
            &weight,
            x.range(0, q8_bytes).unwrap(),
            y.range(0, 4).unwrap(),
            1,
        );
        stream.synchronize().unwrap();
        assert!(short_x.is_err(), "short input subrange accepted");
        assert!(short_y.is_err(), "short output subrange accepted");
    }

    #[test]
    #[ignore = "requires an admitted CUDA device"]
    fn native_matvec_checks_whole_multichunk_ranges_and_aliases() {
        let ctx = CudaContext::new().unwrap();
        let stream = ctx.stream().unwrap();
        let quant = QuantType::Q80;
        let weight_bytes = quant.weight_bytes(4, 32).unwrap();
        let w = ctx.allocate(weight_bytes).unwrap();
        w.write_at(&stream, 0, &vec![0; weight_bytes]).unwrap();
        let weight = NativeWeight::from_buffer(w, quant, 32, 4, None).unwrap();
        let x_bytes = q8_1_bytes(32, 9).unwrap();
        let x = ctx.allocate(x_bytes).unwrap();
        x.write_at(&stream, 0, &vec![0; x_bytes]).unwrap();
        let y = ctx.allocate(144).unwrap();
        y.write_at(&stream, 0, &[0; 144]).unwrap();
        ctx.matvec_native(
            &stream,
            &weight,
            x.range(0, x_bytes).unwrap(),
            y.range(0, 144).unwrap(),
            9,
        )
        .unwrap();
        stream.synchronize().unwrap();
        assert!(
            ctx.matvec_native(
                &stream,
                &weight,
                x.range(0, x_bytes - 4).unwrap(),
                y.range(0, 144).unwrap(),
                9
            )
            .is_err()
        );
        assert!(
            ctx.matvec_native(
                &stream,
                &weight,
                x.range(0, x_bytes).unwrap(),
                y.range(0, 140).unwrap(),
                9
            )
            .is_err()
        );
        // The first output chunk overlaps a later input chunk, not its own first input.
        assert!(
            ctx.matvec_native(
                &stream,
                &weight,
                x.range(0, x_bytes).unwrap(),
                x.range(q8_1_bytes(32, 1).unwrap() * 8, 144).unwrap(),
                9
            )
            .is_err()
        );
        stream.synchronize().unwrap();
    }
}
