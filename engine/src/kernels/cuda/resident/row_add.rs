//! The element-wise residual sum of the Gemma 4 Humanizer step: one launch computing
//! out = x + y in f32.
//!
//! [CudaContext::row_add] queues the kernel on a [DeviceStream] and returns without waiting for the
//! kernel. It allocates nothing, copies nothing and never synchronizes.
//!
//! Every refusal is a BadRequest and happens before any native call. The function requires a usable
//! backend and n a multiple of 32 in 32..=4194304. The function requires that the three ranges hold
//! n floats at 4-byte alignment and that out overlaps no byte of x or y.

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::row_add::{RowAddRaw, row_add_launch};

/// Maximum element count supported by a single [`CudaContext::row_add`] launch.
pub(crate) const MAX_ROW_ADD_ELEMS: usize = 4_194_304;

/// With `fused` set, `out` holds the published bf16 roundtrip (nonfinite sums become 0 with the
/// flag's bit0 set) instead of the plain sum. `fused` requires `flag`.
pub(crate) struct RowAddCall<'b> {
    pub(crate) out: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) n: usize,
    pub(crate) flag: Option<DeviceRange<'b>>,
    pub(crate) fused: bool,
}

impl CudaContext {
    pub(crate) fn row_add(
        &self,
        stream: &DeviceStream,
        call: RowAddCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_row_add(&call)?;
        self.launch_on(stream, |stream_raw| row_add_launch(stream_raw, &raw))
    }

    fn plan_row_add<'b>(&self, call: &RowAddCall<'b>) -> Result<RowAddRaw<'b>, EngError> {
        let (out_raw, x_raw, y_raw) = (
            self.raw_range(&call.out)?,
            self.raw_range(&call.x)?,
            self.raw_range(&call.y)?,
        );
        let bytes = call
            .n
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("the row_add size overflows".to_owned()))?;
        if !(32..=MAX_ROW_ADD_ELEMS).contains(&call.n) || !call.n.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "the row_add needs n as a multiple of 32 up to {MAX_ROW_ADD_ELEMS}, got {}",
                call.n
            )));
        }
        require_fit("out", &call.out, bytes, 4)?;
        require_fit("x", &call.x, bytes, 4)?;
        require_fit("y", &call.y, bytes, 4)?;
        let out = Claim::of("out", &call.out, bytes);
        require_apart(&out, &Claim::of("x", &call.x, bytes))?;
        require_apart(&out, &Claim::of("y", &call.y, bytes))?;
        if call.fused {
            let flag = call
                .flag
                .as_ref()
                .ok_or_else(|| EngError::BadRequest("fused row_add needs a flag".to_owned()))?;
            require_fit("flag", flag, 4, 4)?;
            let flag = Claim::of("flag", flag, 4);
            require_apart(&flag, &out)?;
            require_apart(&flag, &Claim::of("x", &call.x, bytes))?;
            require_apart(&flag, &Claim::of("y", &call.y, bytes))?;
        }
        Ok(RowAddRaw {
            out: out_raw,
            x: x_raw,
            y: y_raw,
            n: call.n,
            flag: call
                .flag
                .as_ref()
                .map(|flag| self.raw_range(flag))
                .transpose()?,
            fused: call.fused,
        })
    }
}

#[cfg(test)]
mod tests;
