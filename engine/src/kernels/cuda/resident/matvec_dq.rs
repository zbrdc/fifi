//! The decode dq matvec multiplies one f32 activation row `x` by a native Q4_K or Q6_K
//! weight. It computes `y[r] = sum_k x[k] * w[r][k]`. It decodes the weights per value
//! and rounds each block's sum in f32. This is not an exact f32 product: the CPU reference
//! holds within `64 * 2^-24 * sum |w x|` (see `tests.rs`). That reference is
//! `reference::weight_value` of `resident/matvec_q/tests.rs`. It transcribes ggml's Q4_K
//! and Q6_K layouts, not the crate's `weights/gguf_dequant.rs`.
//!
//! [CudaContext::matvec_dq] queues ONE kernel on a [DeviceStream] and returns after queuing it. It
//! allocates nothing, copies nothing and never synchronizes.
//!
//! [CudaContext::matvec_dq_native] is the same launch over a [NativeWeight]: the SenseNova
//! decode step's dq route (`FIFI_SENSENOVA_DECODE_GEMM=dq`) takes it for every projection.
//!
//! Every refusal of the conditions below is a BadRequest and happens before any native call. The
//! conditions require a usable backend, type Q4_K or Q6_K, k a positive multiple of 256, and rows
//! above zero. They also require w to hold the rows' blocks and x to hold k floats at 16-byte
//! alignment. `y` must hold rows floats at 4-byte alignment and overlap no byte of w or x. One
//! refusal comes later as a Backend error. A k or rows at or above 2^31 passes these checks,
//! and the native entry refuses it. The native entries of matvec_q, matvec_q5k, matvec_gguf,
//! and matvec_q3k refuse it in the same way.

use std::sync::OnceLock;

use crate::EngError;
use crate::kernels::cuda::NativeWeight;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::matvec_dq::{
    MatvecDqColsRaw, MatvecDqRaw, matvec_dq_cols_launch, matvec_dq_launch,
};
use crate::kernels::cuda::resident::matvec_q::{MatvecCall, QuantType};

const F32: usize = size_of::<f32>();

/// Whether `matvec_dq` serves `ty` (`Q4_K`, `Q5_K`, `Q6_K`, or `Q8_0`). Single source of truth for
/// the kernel, its wrappers, and callers in `family/step`.
pub(crate) fn serves(ty: QuantType) -> bool {
    matches!(
        ty,
        QuantType::Q4K | QuantType::Q5K | QuantType::Q6K | QuantType::Q80
    )
}

/// Eligibility shared by activation preparation and projection launch. The caller checks
/// that f32 rows are available and the row count fits its entry point.
pub(crate) fn serves_role(role: &str, weight: &NativeWeight) -> bool {
    decode_dq_role_enabled(role) && serves(weight.quant()) && weight.k().is_multiple_of(256)
}

/// Returns true for an input with at least one mixer-input role (`attn_q/k/v/qkv/gate`,
/// `ssm_alpha/beta`). Every such role must also bypass `q8_1` via `matvec_dq` under the active
/// `FIFI_CUDA_DECODE_DQ_ROLES` for a true result.
pub(crate) fn all_mix_roles_dq<'a>(
    roles: impl IntoIterator<Item = (&'a str, &'a NativeWeight)>,
) -> bool {
    let mut saw = false;
    for (tag, w) in roles {
        if matches!(
            tag,
            "attn_q" | "attn_k" | "attn_v" | "attn_qkv" | "attn_gate" | "ssm_alpha" | "ssm_beta"
        ) {
            saw = true;
            if !serves_role(tag, w) {
                return false;
            }
        }
    }
    saw
}

/// Comma-separated role list (`FIFI_CUDA_DECODE_DQ_ROLES`) selecting 1-row decode projections
/// that bypass `q8_1` activation quantization. Those projections run via
/// [`CudaContext::matvec_dq_native`] (`Q4_K`, `Q5_K`, `Q6_K`, or `Q8_0`, `k % 256 == 0`). Its
/// default is `attn_q,attn_k,attn_v,attn_qkv,attn_gate,ssm_alpha,ssm_beta`. Set `0`, `off`,
/// or `none` to disable. Supported tags include `all`, `attn_q`, `attn_k`, `attn_v`, `attn_output`,
/// `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out`, `delta_inputs` (`attn_qkv` +
/// `attn_gate`), and `delta_logits` (`ssm_alpha` + `ssm_beta`).
fn decode_dq_role_enabled(role: &str) -> bool {
    if role.is_empty() {
        return false;
    }
    let list = decode_dq_roles();
    if list.is_empty() {
        return false;
    }
    list.iter().any(|entry| {
        entry == "all"
            || entry == role
            || (entry == "delta_inputs" && matches!(role, "attn_qkv" | "attn_gate"))
            || (entry == "delta_logits" && matches!(role, "ssm_alpha" | "ssm_beta"))
    })
}

/// The role list [`decode_dq_role_enabled`] reads, resolved once. It is empty with the switch off.
pub(crate) fn decode_dq_roles() -> &'static [String] {
    static ROLES: OnceLock<Vec<String>> = OnceLock::new();
    ROLES.get_or_init(|| match std::env::var("FIFI_CUDA_DECODE_DQ_ROLES") {
        Ok(raw) => {
            let trimmed = raw.trim().to_ascii_lowercase();
            if trimmed.is_empty() || matches!(trimmed.as_str(), "0" | "off" | "none") {
                Vec::new()
            } else {
                trimmed
                    .split(',')
                    .map(|part| part.trim().to_owned())
                    .filter(|part| !part.is_empty())
                    .collect()
            }
        }
        Err(_) => vec![
            "attn_q".to_owned(),
            "attn_k".to_owned(),
            "attn_v".to_owned(),
            "attn_qkv".to_owned(),
            "attn_gate".to_owned(),
            "ssm_alpha".to_owned(),
            "ssm_beta".to_owned(),
        ],
    })
}

/// One row through one native weight: `y[r] = sum_k x[k] * w[r][k]`.
pub(crate) struct MatvecDqCall<'b> {
    pub(crate) ty: QuantType,
    pub(crate) w: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) k: usize,
    pub(crate) rows: usize,
}

/// `ncols` (1..=8) f32 rows through one native weight into strided output columns (`y_ld >= rows`).
pub(crate) struct MatvecDqColsCall<'b> {
    pub(crate) ty: QuantType,
    pub(crate) w: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) ncols: usize,
    pub(crate) y_ld: usize,
}

// For a single column the byte span is independent of the stride, but the
// native adapter still takes it as a signed 32-bit argument.
fn valid_stride(rows: usize, y_ld: usize) -> bool {
    y_ld >= rows && i32::try_from(y_ld).is_ok()
}

impl CudaContext {
    /// `x` (k floats) through `w` (`rows` rows of native blocks) into `y` (rows floats).
    pub(crate) fn matvec_dq(
        &self,
        stream: &DeviceStream,
        call: MatvecDqCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_matvec_dq(&call)?;
        self.launch_on(stream, |stream_raw| matvec_dq_launch(stream_raw, &raw))
    }

    /// `ncols` (1..=8) f32 rows through `w` into `y[c * y_ld + r]`, bit-identical to `matvec_dq`
    /// per column while streaming each weight block from device memory once.
    pub(crate) fn matvec_dq_cols(
        &self,
        stream: &DeviceStream,
        call: MatvecDqColsCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_matvec_dq_cols(&call)?;
        self.launch_on(stream, |stream_raw| matvec_dq_cols_launch(stream_raw, &raw))
    }

    /// Multi-column (`ncols` in `1..=8`) decode dq matvec over a resident [`NativeWeight`].
    pub(crate) fn matvec_dq_cols_native(
        &self,
        stream: &DeviceStream,
        weight: &NativeWeight,
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
        ncols: usize,
        y_ld: usize,
    ) -> Result<(), EngError> {
        // Role-selected decode enters through the column adapter even for one row.
        // Preserve invalid-stride refusals and leave raw matvec_dq_cols as the oracle.
        #[cfg(all(test, feature = "cuda-arms-qualification"))]
        if ncols == 1
            && weight.quant() == QuantType::Q4K
            && valid_stride(weight.n_rows(), y_ld)
            && crate::kernels::cuda::native::resident::matvec_dq::stream_requested()
        {
            return self.matvec_dq_native(stream, weight, x, y);
        }
        self.matvec_dq_cols(
            stream,
            MatvecDqColsCall {
                ty: weight.quant(),
                w: weight.buffer().range(0, weight.buffer().bytes())?,
                x,
                y,
                k: weight.k(),
                rows: weight.n_rows(),
                ncols,
                y_ld,
            },
        )
    }

    /// Multiplies one f32 row (k floats) through the resident `weight` into `y` (rows floats).
    /// This is the call above over the weight's own type, blocks, `k` and rows. A weight the
    /// kernel does not serve returns the matvec's own `BadRequest`, before any launch. Examples
    /// are a type other than Q4_K or Q6_K, or a `k` that is not a multiple of 256. Nothing else
    /// runs in its place.
    pub(crate) fn matvec_dq_native(
        &self,
        stream: &DeviceStream,
        weight: &NativeWeight,
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.matvec_dq(
            stream,
            MatvecDqCall {
                ty: weight.quant(),
                w: weight.buffer().range(0, weight.buffer().bytes())?,
                x,
                y,
                k: weight.k(),
                rows: weight.n_rows(),
            },
        )
    }

    /// One-row projection for HuggingFace-style tensor prefixes (e.g. `flash_next`). For an enabled
    /// and served mapped role, it runs `matvec_dq_native`. Otherwise it checks, quantizes `x` into
    /// `scratch`, and runs `matvec_native`.
    pub(crate) fn project_1row_prefix(
        &self,
        stream: &DeviceStream,
        prefix: &str,
        weight: &NativeWeight,
        x: DeviceRange<'_>,
        scratch: DeviceRange<'_>,
        y: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if weight.experts().is_some() {
            return Err(EngError::BadRequest(
                "native projection requires a matrix, not an expert stack".into(),
            ));
        }
        let role = prefix
            .rsplit_once('.')
            .map(|(_, tail)| match tail {
                "in_proj_qkv" => "attn_qkv",
                "in_proj_z" => "attn_gate",
                "in_proj_a" => "ssm_alpha",
                "in_proj_b" => "ssm_beta",
                "q_proj" => "attn_q",
                "k_proj" => "attn_k",
                "v_proj" => "attn_v",
                "out_proj" => "ssm_out",
                "o_proj" => "attn_output",
                _ => "",
            })
            .unwrap_or("");
        if serves_role(role, weight) {
            return self.matvec_dq_native(stream, weight, x.slice(0, weight.k() * F32)?, y);
        }
        self.validate_native_projection(weight, x, scratch, y)?;
        self.quantize_q8_1(
            stream,
            crate::kernels::cuda::resident::quantize_q8_1::QuantizeCall {
                x,
                y: scratch,
                k: weight.k(),
                ncols: 1,
            },
        )?;
        self.matvec_native(stream, weight, scratch, y, 1)
    }

    /// One-row projection helper shared by `qwen36/cuda`. For a `role_tag` enabled by
    /// `FIFI_CUDA_DECODE_DQ_ROLES` and a weight served by `matvec_dq`, it uses `matvec_dq_native`
    /// on `x_f32`. Otherwise it runs the unchanged `matvec_q` path over `x_q8`.
    pub(crate) fn project_1row_native(
        &self,
        stream: &DeviceStream,
        role_tag: &str,
        weight: &NativeWeight,
        x_f32: Option<DeviceRange<'_>>,
        x_q8: DeviceRange<'_>,
        y: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let ty = weight.quant();
        if serves_role(role_tag, weight)
            && let Some(x) = x_f32
        {
            return self.matvec_dq_native(stream, weight, x.slice(0, weight.k() * F32)?, y);
        }
        self.matvec_q(
            stream,
            MatvecCall {
                ty,
                w: weight.buffer().range(0, weight.buffer().bytes())?,
                x_q8,
                y,
                k: weight.k(),
                rows: weight.n_rows(),
                ncols: 1,
            },
        )
    }

    fn plan_matvec_dq<'b>(&self, call: &MatvecDqCall<'b>) -> Result<MatvecDqRaw<'b>, EngError> {
        let (k, rows) = (call.k, call.rows);
        let shape = || {
            EngError::BadRequest(
                "matvec_dq needs a Q4_K, Q5_K, Q6_K or Q8_0 weight, k a positive multiple of 256 and rows above zero"
                    .to_owned(),
            )
        };
        if !serves(call.ty) || k == 0 || !k.is_multiple_of(256) || rows == 0 {
            return Err(shape());
        }
        let w_bytes = call.ty.weight_bytes(rows, k).ok_or_else(shape)?;
        let x_bytes = k.checked_mul(F32).ok_or_else(shape)?;
        let y_bytes = rows.checked_mul(F32).ok_or_else(shape)?;
        require_fit("matvec_dq w", &call.w, w_bytes, 16)?;
        require_fit("matvec_dq x", &call.x, x_bytes, 16)?;
        require_fit("matvec_dq y", &call.y, y_bytes, 4)?;
        let y = Claim::of("matvec_dq y", &call.y, y_bytes);
        require_apart(&y, &Claim::of("matvec_dq w", &call.w, w_bytes))?;
        require_apart(&y, &Claim::of("matvec_dq x", &call.x, x_bytes))?;
        Ok(MatvecDqRaw {
            ty: call.ty,
            w: self.raw_range(&call.w)?,
            x: self.raw_range(&call.x)?,
            y: self.raw_range(&call.y)?,
            k,
            rows,
        })
    }

    fn plan_matvec_dq_cols<'b>(
        &self,
        call: &MatvecDqColsCall<'b>,
    ) -> Result<MatvecDqColsRaw<'b>, EngError> {
        let (k, rows, ncols, y_ld) = (call.k, call.rows, call.ncols, call.y_ld);
        let shape = || {
            EngError::BadRequest(
                "matvec_dq_cols needs a Q4_K, Q5_K, Q6_K or Q8_0 weight, k a positive multiple of 256, rows > 0, ncols in 1..=8, and rows <= y_ld <= i32::MAX"
                    .to_owned(),
            )
        };
        if !serves(call.ty)
            || k == 0
            || !k.is_multiple_of(256)
            || rows == 0
            || !(1..=8).contains(&ncols)
            || !valid_stride(rows, y_ld)
        {
            return Err(shape());
        }
        let w_bytes = call.ty.weight_bytes(rows, k).ok_or_else(shape)?;
        let x_bytes = ncols
            .checked_mul(k)
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(shape)?;
        let y_bytes = (ncols - 1)
            .checked_mul(y_ld)
            .and_then(|n| n.checked_add(rows))
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(shape)?;
        require_fit("matvec_dq_cols w", &call.w, w_bytes, 16)?;
        require_fit("matvec_dq_cols x", &call.x, x_bytes, 16)?;
        require_fit("matvec_dq_cols y", &call.y, y_bytes, 4)?;
        let y = Claim::of("matvec_dq_cols y", &call.y, y_bytes);
        require_apart(&y, &Claim::of("matvec_dq_cols w", &call.w, w_bytes))?;
        require_apart(&y, &Claim::of("matvec_dq_cols x", &call.x, x_bytes))?;
        Ok(MatvecDqColsRaw {
            ty: call.ty,
            w: self.raw_range(&call.w)?,
            x: self.raw_range(&call.x)?,
            y: self.raw_range(&call.y)?,
            k,
            rows,
            ncols,
            y_ld,
        })
    }
}

#[cfg(test)]
mod tests;
