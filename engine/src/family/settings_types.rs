//! Shared backend, activation, and KV cache dtype enums used by config, preflight, and admission.

use crate::EngError;
use crate::family::kv_format::KvFormat;
use crate::tensor::Dtype;

/// Target backend for a served engine entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backend {
    Mlx,
    Cuda,
}

/// Returns the target [`Backend`] selected by the active build features.
pub(crate) fn backend_of_build() -> Backend {
    if cfg!(all(
        feature = "native-mlx",
        target_os = "macos",
        target_arch = "aarch64"
    )) {
        Backend::Mlx
    } else if cfg!(all(feature = "native-cuda", target_os = "linux")) {
        Backend::Cuda
    } else {
        Backend::Mlx
    }
}

/// Decode activation and KV-scale dtype selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Activation {
    F32,
    Bf16,
}

/// Returns the lowercase wire name of an [`Activation`] value.
pub(crate) fn activation_name(activation: Activation) -> &'static str {
    match activation {
        Activation::F32 => "f32",
        Activation::Bf16 => "bf16",
    }
}

impl Activation {
    /// Returns the resident tensor [`Dtype`] for this activation.
    pub(crate) fn dtype(self) -> Dtype {
        match self {
            Activation::F32 => Dtype::F32,
            Activation::Bf16 => Dtype::Bf16,
        }
    }

    /// Maps a resident [`Dtype`] back to its [`Activation`] variant.
    #[cfg_attr(
        not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
        allow(dead_code, reason = "only Qwen3.6 resident MLX reads this today")
    )]
    pub(crate) fn of_dtype(dtype: Dtype) -> Option<Self> {
        match dtype {
            Dtype::F32 => Some(Self::F32),
            Dtype::Bf16 => Some(Self::Bf16),
            _ => None,
        }
    }
}

/// Group size along the head dimension for affine 8-bit KV caches.
pub(crate) const Q8_GROUP: u32 = 64;

/// Bit width of affine 8-bit KV cache codes (four codes per `u32` word).
#[cfg_attr(
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code, reason = "only Qwen3.6 resident MLX reads this today")
)]
pub(crate) const Q8_BITS: u32 = 8;

/// KV cache storage form reported by configuration, admission, and served identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvDtype {
    /// F32 KV buffers.
    F32,
    /// Two-byte F16 `LoopStep` planes without scales.
    F16,
    /// BF16 KV buffers at half the storage of F32.
    Bf16,
    /// Eight-bit affine codes, scales, and biases (group 64, bits 8).
    Q8,
}

/// Returns the lowercase wire name of a [`KvDtype`] value.
pub(crate) fn kv_dtype_name(kv: KvDtype) -> &'static str {
    match kv {
        KvDtype::F32 => "f32",
        KvDtype::F16 => "f16",
        KvDtype::Bf16 => "bf16",
        KvDtype::Q8 => "q8",
    }
}

impl KvDtype {
    /// Converts this KV dtype and activation width into a shared [`KvFormat`].
    pub(crate) fn format(self, act: Activation) -> KvFormat {
        match self {
            Self::F32 => KvFormat::F32,
            Self::F16 => KvFormat::F16,
            Self::Bf16 => KvFormat::Bf16,
            Self::Q8 => KvFormat::Affine8 {
                group: Q8_GROUP,
                param_bytes: u32::try_from(act.dtype().byte_width()).expect(
                    "an activation width of more than 4 GiB per element is not a real dtype",
                ),
            },
        }
    }
}

/// Parses a `kv_dtype` configuration value (`f32`, `bf16`, or `q8`).
pub(crate) fn parse_kv_dtype(text: &str) -> Result<KvDtype, EngError> {
    match text {
        "f32" => Ok(KvDtype::F32),
        "bf16" => Ok(KvDtype::Bf16),
        "q8" => Ok(KvDtype::Q8),
        other => Err(EngError::BadRequest(format!(
            "engine config: kv_dtype must be f32, bf16, or q8, got {other:?}"
        ))),
    }
}
