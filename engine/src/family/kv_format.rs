//! The shared K/V byte arithmetic: one format type that states, per plane and per layer, what one
//! cache position costs. The families keep their own enums, parsers and allocation layouts. This
//! module carries only the numbers, so every family that maps its format onto this type computes
//! the same bytes from the same shape.
//!
//! Shape table (bytes of ONE plane of one layer for ONE position — `layer_position_bytes`
//! doubles it for K and V):
//!
//! | variant | payload | scales/params |
//! |---|---|---|
//! | `F16` | `heads*dim*2` | — |
//! | `F32` | `heads*dim*4` | — |
//! | `Bf16` | `heads*dim*2` | — |
//! | `Int8 { group, scale_bytes }` | `heads*dim` | `heads*(dim/group)*scale_bytes` |
//! | `Int4 { group, scale_bytes }` | `heads*(dim/2)` | `heads*(dim/group)*scale_bytes` |
//! | `Int4Asym { group, param_bytes }` | `heads*(dim/2)` | `heads*(dim/group)*param_bytes*2` |
//! | `Affine8 { group, param_bytes }` | `heads*dim` | `heads*(dim/group)*param_bytes*2` |
//!
//! The two Int8 shapes are byte-equal at `{ group: 32, scale_bytes: 1 }` vs
//! `{ group: 64, param_bytes: 1 }`-style coincidences. The affine form carries a scale AND a bias
//! per group, so `param_bytes` counts one of the two.

use crate::EngError;

#[allow(
    dead_code,
    reason = "Phase C Group C physical-backing descriptor derived from authoritative KvFormat"
)]
pub(crate) mod block_repr;
#[allow(
    dead_code,
    reason = "Phase C unified KV precision policy, capability triad, and resolver"
)]
pub(crate) mod policy;
pub(crate) mod structural_key;

#[allow(
    unused_imports,
    reason = "re-exported shared precision contracts for Group C, LoopStep, and server callers"
)]
pub(crate) use block_repr::{
    BLOCK_TABLE_ENTRY_BYTES, DEFAULT_PLANE_ALIGN, KvAddressingLayout, KvAxisOrder, KvBlockKind,
    KvBlockReprDesc, KvBlockSubplane, KvCapacityBounds, KvPageAlignedBlockPlan, KvPlaneLayout,
    KvPlaneRole, KvReprDigestVersion, KvReprProvenance, KvSidecarPlacement, KvSinkSidecarLayout,
    KvStorageFootprintReport, parse_versioned_repr_digest,
};
#[allow(
    unused_imports,
    reason = "re-exported shared precision contracts for Group C, LoopStep, and server callers"
)]
pub(crate) use policy::{
    KvCandidateCapability, KvCapabilityTriad, KvFallbackReason, KvPrecisionOverride,
    KvPrecisionPolicy, KvPrecisionPreset, KvPrecisionResolution, KvQualificationScope,
};

/// Orthogonal head-dimension basis applied to cached K/V planes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[allow(
    dead_code,
    reason = "shared KV transform contract across CUDA, Inkling, Honeycomb, and host persistence"
)]
pub(crate) enum KvBasis {
    /// Standard unrotated head basis.
    #[default]
    None,
    /// Normalized Sylvester Walsh-Hadamard transform of order 128 (`H_128`, e.g. Inkling 2).
    SylvesterFwht128,
    /// Normalized Sylvester Walsh-Hadamard transform of order 256 (`H_256`, e.g. Qwen3.6 / Raon-1).
    SylvesterFwht256,
}

#[allow(
    dead_code,
    reason = "shared KV transform contract across CUDA, Inkling, Honeycomb, and host persistence"
)]
impl KvBasis {
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::SylvesterFwht128 => 1,
            Self::SylvesterFwht256 => 2,
        }
    }

    pub(crate) fn from_code(code: u8) -> Result<Self, EngError> {
        match code {
            0 => Ok(Self::None),
            1 => Ok(Self::SylvesterFwht128),
            2 => Ok(Self::SylvesterFwht256),
            _ => Err(EngError::Checkpoint(format!(
                "kv transform: unknown basis code {code}"
            ))),
        }
    }

    pub(crate) const fn required_head_dim(self) -> Option<u64> {
        match self {
            Self::None => None,
            Self::SylvesterFwht128 => Some(128),
            Self::SylvesterFwht256 => Some(256),
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SylvesterFwht128 => "fwht128",
            Self::SylvesterFwht256 => "fwht256",
        }
    }
}

/// Rademacher diagonal sign policy `D_l = diag(±1)` paired with [`KvBasis`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[allow(
    dead_code,
    reason = "shared KV transform contract across CUDA, Inkling, Honeycomb, and host persistence"
)]
pub(crate) enum KvSignPolicy {
    /// Identity diagonal `D = I` (plain `H_d` or unrotated basis).
    #[default]
    None,
    /// Deterministic per-layer SplitMix64 Rademacher diagonal derived from `(salt, layer_ordinal)`.
    SplitMix64LayerV1 { salt: u64 },
}

#[allow(
    dead_code,
    reason = "shared KV transform contract across CUDA, Inkling, Honeycomb, and host persistence"
)]
impl KvSignPolicy {
    /// Default salt used by fifi's randomized Walsh-Hadamard KV paths.
    pub(crate) const DEFAULT_SALT: u64 = 0x517c_c1b7_2722_0a95;

    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::SplitMix64LayerV1 { .. } => 1,
        }
    }

    pub(crate) const fn salt(self) -> u64 {
        match self {
            Self::None => 0,
            Self::SplitMix64LayerV1 { salt } => salt,
        }
    }

    /// Deterministic non-zero layer seed for `layer_ordinal` (`0` for `Self::None`).
    pub(crate) const fn layer_seed(self, layer_ordinal: usize) -> u64 {
        match self {
            Self::None => 0,
            Self::SplitMix64LayerV1 { salt } => {
                let mix = (layer_ordinal as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                (salt ^ mix) | 1
            }
        }
    }
}

/// High-precision leading attention-sink preservation policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[allow(
    dead_code,
    reason = "shared KV transform contract across CUDA, Inkling, Honeycomb, and host persistence"
)]
pub(crate) enum KvSinkPolicy {
    /// All token positions share the primary KV representation.
    #[default]
    None,
    /// Leading `tokens` positions (`pos < tokens`) are preserved at full `Int8G32` precision.
    PreserveInt8 { tokens: u16 },
    /// Leading `tokens` positions (`pos < tokens`) are preserved in an `F16` sidecar buffer.
    PreserveF16 { tokens: u16 },
}

#[allow(
    dead_code,
    reason = "shared KV transform contract across CUDA, Inkling, Honeycomb, and host persistence"
)]
impl KvSinkPolicy {
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::PreserveInt8 { .. } => 1,
            Self::PreserveF16 { .. } => 2,
        }
    }

    pub(crate) const fn tokens(self) -> u16 {
        match self {
            Self::None => 0,
            Self::PreserveInt8 { tokens } | Self::PreserveF16 { tokens } => tokens,
        }
    }
}

/// Stored representation inside each physical plane relative to its declared [`KvFormat`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[allow(
    dead_code,
    reason = "distinguishes native KV storage from sub-byte research carrier encodings"
)]
pub(crate) enum KvStoredRepr {
    /// Values are stored directly in the plane's declared [`KvFormat`].
    #[default]
    Native,
    /// Experimental symmetric Int4 (`[-7..7]`) packed in `Int8 { group: 32, scale_bytes: 2 }` planes.
    Int4SymCarrier,
    /// Experimental asymmetric affine Int4 round-tripped in `F16` planes.
    Int4AsymCarrier,
}

#[allow(
    dead_code,
    reason = "distinguishes native KV storage from sub-byte research carrier encodings"
)]
impl KvStoredRepr {
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::Native => 0,
            Self::Int4SymCarrier => 1,
            Self::Int4AsymCarrier => 2,
        }
    }

    pub(crate) fn from_code(code: u8) -> Result<Self, EngError> {
        match code {
            0 => Ok(Self::Native),
            1 => Ok(Self::Int4SymCarrier),
            2 => Ok(Self::Int4AsymCarrier),
            _ => Err(EngError::Checkpoint(format!(
                "kv transform: unknown stored representation code {code}"
            ))),
        }
    }

    pub(crate) const fn tag(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Int4SymCarrier => "q4sym-carrier",
            Self::Int4AsymCarrier => "q4asym-carrier",
        }
    }

    pub(crate) const fn is_native(self) -> bool {
        matches!(self, Self::Native)
    }
}

/// Environment variable controlling Walsh-Hadamard KV rotation (`KvTransformMeta`).
/// Single authoritative definition shared across `step::attend` and CUDA relative attention.
#[cfg_attr(
    not(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "used by step::attend (CUDA and Apple Silicon Metal) and CUDA attention modules"
    )
)]
pub(crate) const KV_HADAMARD_VAR: &str = "FIFI_KV_HADAMARD";

/// Authoritative snapshot-compatibility metadata for a transformed or carrier-encoded KV plane:
/// orthogonal basis, diagonal sign configuration, sink preservation policy, and stored
/// representation.
///
/// Defaults to [`Self::NONE`] everywhere until qualification passes for a given hardware and
/// model scope. Paired with [`KvFormat`] across `StepStateLayout`, `State`, `SnapshotShape`,
/// `StateIdentity`, `LoopStep`, Honeycomb `CausalChunkNamespace`, `ParkIdentity`, and disk
/// `LoadIdentity`, kept separate from secondary `derived_state` caches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[allow(
    dead_code,
    reason = "shared KV transform contract across CUDA, Inkling, Honeycomb, and persistence"
)]
pub(crate) struct KvTransformMeta {
    pub(crate) basis: KvBasis,
    pub(crate) sign: KvSignPolicy,
    pub(crate) sink: KvSinkPolicy,
    pub(crate) repr: KvStoredRepr,
}

#[allow(
    dead_code,
    reason = "shared KV transform contract across CUDA, Inkling, Honeycomb, and persistence"
)]
impl KvTransformMeta {
    pub(crate) const NONE: Self = Self {
        basis: KvBasis::None,
        sign: KvSignPolicy::None,
        sink: KvSinkPolicy::None,
        repr: KvStoredRepr::Native,
    };

    /// Randomized `D*H_256` (`head_dim = 256`) stored directly in native `Int8G32` planes.
    pub(crate) const FWHT_Q8_D256: Self = Self {
        basis: KvBasis::SylvesterFwht256,
        sign: KvSignPolicy::SplitMix64LayerV1 {
            salt: KvSignPolicy::DEFAULT_SALT,
        },
        sink: KvSinkPolicy::None,
        repr: KvStoredRepr::Native,
    };

    /// Randomized `D*H_128` (`head_dim = 128`) stored directly in native `Int8` planes.
    pub(crate) const FWHT_Q8_D128: Self = Self {
        basis: KvBasis::SylvesterFwht128,
        sign: KvSignPolicy::SplitMix64LayerV1 {
            salt: KvSignPolicy::DEFAULT_SALT,
        },
        sink: KvSinkPolicy::None,
        repr: KvStoredRepr::Native,
    };

    /// Randomized `D*H_128` (`head_dim = 128`) with 4-token F16 sink sidecar.
    pub(crate) const FWHT_Q8_D128_SINK4_F16: Self = Self {
        basis: KvBasis::SylvesterFwht128,
        sign: KvSignPolicy::SplitMix64LayerV1 {
            salt: KvSignPolicy::DEFAULT_SALT,
        },
        sink: KvSinkPolicy::PreserveF16 { tokens: 4 },
        repr: KvStoredRepr::Native,
    };

    /// Randomized `D*H_256` (`head_dim = 256`) with 4-token F16 sink sidecar for native packed low-bit KV.
    pub(crate) const FWHT_D256_SINK4_F16: Self = Self {
        basis: KvBasis::SylvesterFwht256,
        sign: KvSignPolicy::SplitMix64LayerV1 {
            salt: KvSignPolicy::DEFAULT_SALT,
        },
        sink: KvSinkPolicy::PreserveF16 { tokens: 4 },
        repr: KvStoredRepr::Native,
    };

    /// Plain `H_256` (`D = I`, `head_dim = 256`) with 4-token F16 sink sidecar (asymmetric Int4).
    pub(crate) const H256_SINK4_F16: Self = Self {
        basis: KvBasis::SylvesterFwht256,
        sign: KvSignPolicy::None,
        sink: KvSinkPolicy::PreserveF16 { tokens: 4 },
        repr: KvStoredRepr::Native,
    };

    /// Plain `H_128` (`D = I`, `head_dim = 128`) with 4-token F16 sink sidecar (asymmetric Int4).
    pub(crate) const H128_SINK4_F16: Self = Self {
        basis: KvBasis::SylvesterFwht128,
        sign: KvSignPolicy::None,
        sink: KvSinkPolicy::PreserveF16 { tokens: 4 },
        repr: KvStoredRepr::Native,
    };

    /// Research-only unrotated symmetric Int4 (`[-7..7]`) over Int8G32 carrier planes.
    pub(crate) const RESEARCH_Q4_SYM_PLAIN: Self = Self {
        basis: KvBasis::None,
        sign: KvSignPolicy::None,
        sink: KvSinkPolicy::None,
        repr: KvStoredRepr::Int4SymCarrier,
    };

    /// Research-only `D*H_256` symmetric Int4 (`[-7..7]`) over Int8G32 carrier planes.
    pub(crate) const RESEARCH_Q4_SYM_DH256: Self = Self {
        basis: KvBasis::SylvesterFwht256,
        sign: KvSignPolicy::SplitMix64LayerV1 {
            salt: KvSignPolicy::DEFAULT_SALT,
        },
        sink: KvSinkPolicy::None,
        repr: KvStoredRepr::Int4SymCarrier,
    };

    /// Research-only `D*H_256` symmetric Int4 with first 4 positions kept at Int8G32.
    pub(crate) const RESEARCH_Q4_SYM_DH256_SINK4: Self = Self {
        basis: KvBasis::SylvesterFwht256,
        sign: KvSignPolicy::SplitMix64LayerV1 {
            salt: KvSignPolicy::DEFAULT_SALT,
        },
        sink: KvSinkPolicy::PreserveInt8 { tokens: 4 },
        repr: KvStoredRepr::Int4SymCarrier,
    };

    /// Research-only plain `H_256` asymmetric Int4 round-tripped in F16 carrier planes.
    pub(crate) const RESEARCH_Q4_ASYM_H256: Self = Self {
        basis: KvBasis::SylvesterFwht256,
        sign: KvSignPolicy::None,
        sink: KvSinkPolicy::None,
        repr: KvStoredRepr::Int4AsymCarrier,
    };

    /// Structural Hadamard native Int8 preset for a given `head_dim`, where implemented.
    pub(crate) const fn for_head_dim(head_dim: u64) -> Option<Self> {
        match head_dim {
            128 => Some(Self::FWHT_Q8_D128),
            256 => Some(Self::FWHT_Q8_D256),
            _ => None,
        }
    }

    /// Strict parser for explicit opt-in switches. Unknown names fail closed.
    pub(crate) fn parse(raw: &str) -> Result<Self, EngError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "off" | "0" => Ok(Self::NONE),
            "1" | "dh256" | "q8_dh256" | "int8_dh256" => Ok(Self::FWHT_Q8_D256),
            "dh128" | "q8_dh128" | "int8_dh128" => Ok(Self::FWHT_Q8_D128),
            "q4_sym_plain" | "int4_sym_plain" => Ok(Self::RESEARCH_Q4_SYM_PLAIN),
            "q4_sym_dh256" | "int4_sym_dh256" => Ok(Self::RESEARCH_Q4_SYM_DH256),
            "q4_sym_dh256_sink4" | "int4_sym_dh256_sink4" => Ok(Self::RESEARCH_Q4_SYM_DH256_SINK4),
            "q4_asym_h256" | "int4_asym_h256" => Ok(Self::RESEARCH_Q4_ASYM_H256),
            other => Err(EngError::BadRequest(format!(
                "kv transform: unknown mode {other:?}; expected none, q8_dh256, q8_dh128, \
                 q4_sym_plain, q4_sym_dh256, q4_sym_dh256_sink4, or q4_asym_h256"
            ))),
        }
    }

    /// Resolves an opt-in KV transform value against an explicit `(head_dim, allow_carriers)`
    /// structural capability pair, mapping generic truthy toggles (`1`/`on`/`true`) to
    /// [`Self::for_head_dim`].
    pub(crate) fn parse_for_geometry(
        env_name: &str,
        raw: Option<&str>,
        head_dim: u64,
        allow_carriers: bool,
    ) -> Result<Self, EngError> {
        let Some(raw) = raw else {
            return Ok(Self::NONE);
        };
        let norm = raw.trim().to_ascii_lowercase();
        let tx = match norm.as_str() {
            "" | "0" | "off" | "false" | "none" => Self::NONE,
            "1" | "on" | "true" => Self::for_head_dim(head_dim).ok_or_else(|| {
                EngError::BadRequest(format!(
                    "{env_name}={raw:?} requires supported Hadamard head_dim (128 or 256), got {head_dim}"
                ))
            })?,
            _ => Self::parse(raw)?,
        };
        if tx.is_none() {
            return Ok(Self::NONE);
        }
        if !allow_carriers && !tx.repr.is_native() {
            return Err(EngError::BadRequest(format!(
                "{env_name}={raw:?} requires research carrier support"
            )));
        }
        if let Some(expected_hd) = tx.basis.required_head_dim()
            && expected_hd != head_dim
        {
            return Err(EngError::BadRequest(format!(
                "{env_name}={raw:?} expects head_dim={expected_hd}, model has head_dim={head_dim}"
            )));
        }
        Ok(tx)
    }

    /// Reads and validates an opt-in KV transform environment variable for `head_dim`.
    pub(crate) fn parse_env_for_head_dim(
        env_name: &str,
        head_dim: u64,
        allow_carriers: bool,
    ) -> Result<Self, EngError> {
        let Ok(raw) = std::env::var(env_name) else {
            return Ok(Self::NONE);
        };
        Self::parse_for_geometry(env_name, Some(&raw), head_dim, allow_carriers)
    }

    /// Appends a persisted disk-namespace transform suffix for an active `tx`.
    pub(crate) fn append_disk_tag(tx: Self, path: &mut String) {
        if !tx.is_none() {
            use std::fmt::Write as _;
            let _ = write!(path, "; tx={}", tx.tag());
        }
    }

    pub(crate) const fn is_none(self) -> bool {
        matches!(
            (self.basis, self.sign, self.sink, self.repr),
            (
                KvBasis::None,
                KvSignPolicy::None,
                KvSinkPolicy::None,
                KvStoredRepr::Native
            )
        )
    }

    pub(crate) const fn uses_hadamard(self) -> bool {
        !matches!(self.basis, KvBasis::None)
    }

    pub(crate) const fn uses_fused_kv8(self) -> bool {
        self.uses_hadamard() && self.repr.is_native() && matches!(self.sink, KvSinkPolicy::None)
    }

    pub(crate) const fn is_int4_sym(self) -> bool {
        matches!(self.repr, KvStoredRepr::Int4SymCarrier)
    }

    pub(crate) const fn is_int4_asym(self) -> bool {
        matches!(self.repr, KvStoredRepr::Int4AsymCarrier)
    }

    pub(crate) const fn sink_tokens(self) -> usize {
        self.sink.tokens() as usize
    }

    pub(crate) const fn preserves_f16_sinks(self) -> bool {
        matches!(self.sink, KvSinkPolicy::PreserveF16 { tokens } if tokens > 0)
    }

    pub(crate) const fn layer_seed(self, layer_ordinal: usize) -> u64 {
        self.sign.layer_seed(layer_ordinal)
    }

    /// Validates internal consistency of `basis`, `sign`, `sink`, and `repr` for `head_dim`.
    pub(crate) fn validate(self, head_dim: u64) -> Result<(), EngError> {
        if let Some(need) = self.basis.required_head_dim()
            && head_dim != need
        {
            return Err(EngError::BadRequest(format!(
                "kv transform: basis {} requires head_dim {need}, got {head_dim}",
                self.basis.label()
            )));
        }
        if matches!(self.basis, KvBasis::None) && !matches!(self.sign, KvSignPolicy::None) {
            return Err(EngError::BadRequest(
                "kv transform: sign policy requires a non-identity basis".to_owned(),
            ));
        }
        if matches!(
            self.sink,
            KvSinkPolicy::PreserveInt8 { tokens: 0 } | KvSinkPolicy::PreserveF16 { tokens: 0 }
        ) {
            return Err(EngError::BadRequest(
                "kv transform: sink preservation policy requires tokens > 0".to_owned(),
            ));
        }
        if self.is_int4_sym() && matches!(self.sink, KvSinkPolicy::PreserveF16 { .. }) {
            return Err(EngError::BadRequest(
                "kv transform: Int4SymCarrier requires PreserveInt8 sink policy, not PreserveF16"
                    .to_owned(),
            ));
        }
        if self.is_int4_asym() && matches!(self.sink, KvSinkPolicy::PreserveInt8 { .. }) {
            return Err(EngError::BadRequest(
                "kv transform: Int4AsymCarrier requires PreserveF16 sink policy, not PreserveInt8"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Validates both internal consistency and compatibility with physical K/V plane formats.
    pub(crate) fn validate_for_formats(
        self,
        k_format: KvFormat,
        v_format: Option<KvFormat>,
        head_dim: u64,
    ) -> Result<(), EngError> {
        self.validate(head_dim)?;
        if self.is_none() {
            return Ok(());
        }
        let int8_g32 = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let is_f16_pair =
            k_format == KvFormat::F16 && v_format.is_none_or(|vf| vf == KvFormat::F16);
        let is_int8_g32_pair = k_format == int8_g32 && v_format.is_none_or(|vf| vf == int8_g32);
        match self.repr {
            KvStoredRepr::Int4SymCarrier => {
                if !is_int8_g32_pair {
                    return Err(EngError::BadRequest(format!(
                        "kv transform: Int4SymCarrier requires native int8-g32 planes (got k={k_format:?}, v={v_format:?})"
                    )));
                }
            }
            KvStoredRepr::Int4AsymCarrier => {
                if !is_f16_pair {
                    return Err(EngError::BadRequest(format!(
                        "kv transform: Int4AsymCarrier requires native F16 planes (got k={k_format:?}, v={v_format:?})"
                    )));
                }
            }
            KvStoredRepr::Native => {
                if matches!(k_format, KvFormat::F32 | KvFormat::Bf16)
                    || matches!(v_format, Some(KvFormat::F32 | KvFormat::Bf16))
                {
                    return Err(EngError::BadRequest(format!(
                        "kv transform: unsupported format for native transform (k={k_format:?}, v={v_format:?})"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Fixed 16-byte little-endian canonical encoding for chunk namespaces and snapshot validation.
    pub(crate) fn encode_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0] = self.basis.code();
        out[1] = self.sign.code();
        out[2] = self.sink.code();
        out[3] = self.repr.code();
        out[4..6].copy_from_slice(&self.sink.tokens().to_le_bytes());
        out[8..16].copy_from_slice(&self.sign.salt().to_le_bytes());
        out
    }

    /// Decodes a 16-byte canonical encoding, refusing unknown codes, dirty padding, or
    /// internally contradictory fields fail-closed.
    pub(crate) fn decode_bytes(bytes: &[u8; 16], head_dim: u64) -> Result<Self, EngError> {
        if bytes[6..8] != [0, 0] {
            return Err(EngError::Checkpoint(
                "kv transform: non-zero reserved header bytes".to_owned(),
            ));
        }
        let basis = KvBasis::from_code(bytes[0])?;
        let sink_tokens = u16::from_le_bytes([bytes[4], bytes[5]]);
        let salt = u64::from_le_bytes(bytes[8..16].try_into().expect("8-byte salt slice"));
        let sign = match bytes[1] {
            0 => {
                if salt != 0 {
                    return Err(EngError::Checkpoint(
                        "kv transform: non-zero salt for identity sign policy".to_owned(),
                    ));
                }
                KvSignPolicy::None
            }
            1 => KvSignPolicy::SplitMix64LayerV1 { salt },
            other => {
                return Err(EngError::Checkpoint(format!(
                    "kv transform: unknown sign policy code {other}"
                )));
            }
        };
        let sink = match bytes[2] {
            0 => {
                if sink_tokens != 0 {
                    return Err(EngError::Checkpoint(
                        "kv transform: non-zero sink count for SinkPolicy::None".to_owned(),
                    ));
                }
                KvSinkPolicy::None
            }
            1 => KvSinkPolicy::PreserveInt8 {
                tokens: sink_tokens,
            },
            2 => KvSinkPolicy::PreserveF16 {
                tokens: sink_tokens,
            },
            other => {
                return Err(EngError::Checkpoint(format!(
                    "kv transform: unknown sink policy code {other}"
                )));
            }
        };
        let repr = KvStoredRepr::from_code(bytes[3])?;
        let meta = Self {
            basis,
            sign,
            sink,
            repr,
        };
        meta.validate(head_dim)?;
        Ok(meta)
    }

    /// Canonical snapshot label fragment (`None` for [`Self::NONE`], so legacy descriptors
    /// stay unchanged).
    pub(crate) fn canonical_tag(self) -> Option<String> {
        if self.is_none() {
            return None;
        }
        let sign = match self.sign {
            KvSignPolicy::None => "id".to_owned(),
            KvSignPolicy::SplitMix64LayerV1 { salt } => format!("sm64v1:{salt:016x}"),
        };
        let sink = match self.sink {
            KvSinkPolicy::None => "sink0".to_owned(),
            KvSinkPolicy::PreserveInt8 { tokens } => format!("sink{tokens}:q8"),
            KvSinkPolicy::PreserveF16 { tokens } => format!("sink{tokens}:f16"),
        };
        if self.repr.is_native() {
            Some(format!("{}/{sign}/{sink}", self.basis.label()))
        } else {
            Some(format!(
                "{}/{sign}/{sink}/{}",
                self.basis.label(),
                self.repr.tag()
            ))
        }
    }

    /// Stable non-empty identity label (`"none"` for [`Self::NONE`]).
    pub(crate) fn tag(self) -> String {
        self.canonical_tag().unwrap_or_else(|| "none".to_owned())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KvFormat {
    /// 2-byte elements, no scales.
    F16,
    /// 4-byte elements, no scales.
    F32,
    /// 2-byte elements with reduced mantissa (bfloat16). It has the same payload size as F16.
    Bf16,
    /// 1-byte codes, `scale_bytes` of scale per group of `group` elements.
    Int8 { group: u32, scale_bytes: u32 },
    /// 6-bit packed codes (`4+2` split-plane: `dim/2` low-nibble + `dim/4` high-crumb bytes),
    /// `scale_bytes` of scale per group of `group` elements.
    #[allow(
        dead_code,
        reason = "Phase C P1 packed 6-bit KV representation with 4+2 split-plane coalesced loads"
    )]
    Int6 { group: u32, scale_bytes: u32 },
    /// 5-bit packed codes (`4+1` split-plane: `dim/2` low-nibble + `dim/8` high-bit bytes),
    /// `scale_bytes` of scale per group of `group` elements.
    #[allow(
        dead_code,
        reason = "Phase C P2 packed 5-bit KV representation with 4+1 split-plane coalesced loads"
    )]
    Int5 { group: u32, scale_bytes: u32 },
    /// 4-bit packed codes (2 elements per byte), `scale_bytes` of scale per group of `group` elements.
    #[allow(
        dead_code,
        reason = "KV-format-agnostic layout variant exercised by dormant block tests and staged 4-bit kernels"
    )]
    Int4 { group: u32, scale_bytes: u32 },
    /// 4-bit packed affine codes (2 elements per byte), scale AND min/bias of `param_bytes` per group.
    #[allow(
        dead_code,
        reason = "staged asymmetric 4-bit KV format for qualification and memory accounting"
    )]
    Int4Asym { group: u32, param_bytes: u32 },
    /// 1-byte affine codes, a scale AND a bias of `param_bytes` each per group.
    Affine8 { group: u32, param_bytes: u32 },
    /// 1-byte FP8 E4M3 payload with optional `scale_bytes` per `group` (`scale_bytes == 0` for
    /// unscaled data).
    #[allow(
        dead_code,
        reason = "hardware-conditional FP8 E4M3 representation retained for native sm_89+/sm_120 paths"
    )]
    Fp8E4m3 { group: u32, scale_bytes: u32 },
    /// OCP MXFP8: 1-byte FP8 elements + 1-byte E8M0 shared exponent per `group` (typically 32).
    #[allow(
        dead_code,
        reason = "hardware-conditional MXFP8 representation retained for native acceleration"
    )]
    MxFp8 { group: u32 },
    /// OCP MXFP4: 4-bit E2M1 packed (`dim/2`) + 1-byte E8M0 shared exponent per `group` (typically 32).
    #[allow(
        dead_code,
        reason = "hardware-conditional MXFP4 representation retained for native acceleration"
    )]
    MxFp4 { group: u32 },
    /// NVIDIA NVFP4: 4-bit E2M1 packed (`dim/2`) + 1-byte UE4M3 micro-scale per `group` (typically
    /// 16). Adds `global_scale_bytes` per row (`4` for per-row FP32, or `0` for block-amortized
    /// storage in `KvBlockReprDesc`).
    #[allow(
        dead_code,
        reason = "hardware-conditional NVFP4 representation with explicit second-level scale accounting"
    )]
    NvFp4 { group: u32, global_scale_bytes: u32 },
    /// Exploratory 3-bit packed symmetric codes (`3*dim/8` bytes) + group scales + optional
    /// `qjl_bits`-per-dim unbiased inner-product residual sign plane (TurboQuant QJL).
    #[allow(
        dead_code,
        reason = "exploratory 3-bit + QJL representation with full residual and scale accounting"
    )]
    Int3Qjl {
        group: u32,
        scale_bytes: u32,
        qjl_bits: u32,
    },
}

/// One K/V plane's row shape (per layer, per position). No `planes` field: mixed-plane
/// formats exist, so bytes are computed per plane and the caller doubles for K+V.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvRowShape {
    pub heads_kv: u64,
    pub head_dim: u64,
}

fn checked_mul2(a: u64, b: u64) -> Result<u64, EngError> {
    a.checked_mul(b)
        .ok_or_else(|| EngError::MemoryPlan("kv format: position bytes overflow u64".to_owned()))
}

fn checked_add2(a: u64, b: u64) -> Result<u64, EngError> {
    a.checked_add(b)
        .ok_or_else(|| EngError::MemoryPlan("kv format: position bytes overflow u64".to_owned()))
}

#[allow(
    dead_code,
    reason = "authoritative KV format constants, split-plane geometry, and parser shared across families"
)]
impl KvFormat {
    pub(crate) const INT8_G32: Self = Self::Int8 {
        group: 32,
        scale_bytes: 2,
    };
    pub(crate) const INT8_G64: Self = Self::Int8 {
        group: 64,
        scale_bytes: 2,
    };
    pub(crate) const INT6_G32: Self = Self::Int6 {
        group: 32,
        scale_bytes: 2,
    };
    pub(crate) const INT5_G32: Self = Self::Int5 {
        group: 32,
        scale_bytes: 2,
    };
    pub(crate) const INT4_G32: Self = Self::Int4 {
        group: 32,
        scale_bytes: 2,
    };
    pub(crate) const INT4_G64: Self = Self::Int4 {
        group: 64,
        scale_bytes: 2,
    };
    pub(crate) const INT4_ASYM_G32: Self = Self::Int4Asym {
        group: 32,
        param_bytes: 2,
    };
    pub(crate) const FP8_E4M3_UNSCALED: Self = Self::Fp8E4m3 {
        group: 1,
        scale_bytes: 0,
    };
    pub(crate) const MXFP8_G32: Self = Self::MxFp8 { group: 32 };
    pub(crate) const MXFP4_G32: Self = Self::MxFp4 { group: 32 };
    pub(crate) const NVFP4_G16_ROW: Self = Self::NvFp4 {
        group: 16,
        global_scale_bytes: 4,
    };
    pub(crate) const NVFP4_G16_BLOCK: Self = Self::NvFp4 {
        group: 16,
        global_scale_bytes: 0,
    };
    pub(crate) const INT3_QJL_G32: Self = Self::Int3Qjl {
        group: 32,
        scale_bytes: 2,
        qjl_bits: 1,
    };
    pub(crate) const INT3_SYM_G32: Self = Self::Int3Qjl {
        group: 32,
        scale_bytes: 2,
        qjl_bits: 0,
    };

    /// Returns `true` for unquantized floating-point formats (`F16`, `BF16`, `F32`).
    pub(crate) const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32)
    }

    /// Returns `true` for quantized or reduced-precision formats relative to F16/BF16/F32 references.
    pub(crate) const fn is_lossy(self) -> bool {
        !self.is_float()
    }

    /// Formats a `(local, global)` KV format pair as a single canonical representation label.
    pub(crate) fn pair_label(local: Self, global: Self) -> String {
        if local == global {
            global.canonical_name()
        } else {
            format!("{}/{}", local.canonical_name(), global.canonical_name())
        }
    }

    /// Canonical format label used across snapshots, traces, and capability APIs.
    pub(crate) fn canonical_name(self) -> String {
        match self {
            Self::F16 => "f16".to_owned(),
            Self::F32 => "f32".to_owned(),
            Self::Bf16 => "bf16".to_owned(),
            Self::Int8 {
                group: 32,
                scale_bytes: 2,
            } => "int8-g32".to_owned(),
            Self::Int8 { group, scale_bytes } => format!("int8-g{group}-s{scale_bytes}"),
            Self::Int6 {
                group: 32,
                scale_bytes: 2,
            } => "int6-g32".to_owned(),
            Self::Int6 { group, scale_bytes } => format!("int6-g{group}-s{scale_bytes}"),
            Self::Int5 {
                group: 32,
                scale_bytes: 2,
            } => "int5-g32".to_owned(),
            Self::Int5 { group, scale_bytes } => format!("int5-g{group}-s{scale_bytes}"),
            Self::Int4 { group, scale_bytes } => format!("int4-g{group}-s{scale_bytes}"),
            Self::Int4Asym { group, param_bytes } => format!("int4-asym-g{group}-p{param_bytes}"),
            Self::Affine8 { group, param_bytes } => format!("affine8-g{group}-p{param_bytes}"),
            Self::Fp8E4m3 { group, scale_bytes } => format!("fp8-e4m3-g{group}-s{scale_bytes}"),
            Self::MxFp8 { group } => format!("mxfp8-g{group}"),
            Self::MxFp4 { group } => format!("mxfp4-g{group}"),
            Self::NvFp4 {
                group,
                global_scale_bytes,
            } => format!("nvfp4-g{group}-gs{global_scale_bytes}"),
            Self::Int3Qjl {
                group,
                scale_bytes,
                qjl_bits,
            } => format!("int3-qjl{qjl_bits}-g{group}-s{scale_bytes}"),
        }
    }

    /// Parses one plane format token (`f16`, `bf16`, `f32`, `q8`/`int8_g32`, `int8_g64`,
    /// `int6_g32`, `int5_g32`, `int4_g32`, `int4_g64`, `int4_g32_asym`, `fp8_e4m3`, `mxfp8`,
    /// `mxfp4`, `nvfp4`, `int3_qjl`).
    pub(crate) fn parse_token(raw: &str) -> Result<Self, EngError> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            "f32" | "fp32" => Ok(Self::F32),
            "q8" | "int8" | "int8_g32" | "q8_g32" => Ok(Self::INT8_G32),
            "int8_g64" | "q8_g64" => Ok(Self::INT8_G64),
            "q6" | "int6" | "int6_g32" | "q6_g32" => Ok(Self::INT6_G32),
            "q5" | "int5" | "int5_g32" | "q5_g32" => Ok(Self::INT5_G32),
            "q4" | "int4" | "int4_g32" | "int4_g32_sym" | "q4_g32" => Ok(Self::INT4_G32),
            "int4_g64" | "int4_g64_sym" | "q4_g64" => Ok(Self::INT4_G64),
            "int4_asym" | "int4_g32_asym" | "q4_asym" | "q4_g32_asym" => Ok(Self::INT4_ASYM_G32),
            "fp8" | "fp8_e4m3" => Ok(Self::FP8_E4M3_UNSCALED),
            "mxfp8" | "mxfp8_g32" => Ok(Self::MXFP8_G32),
            "mxfp4" | "mxfp4_g32" => Ok(Self::MXFP4_G32),
            "nvfp4" | "nvfp4_g16" | "nvfp4_g16_row" => Ok(Self::NVFP4_G16_ROW),
            "nvfp4_blk" | "nvfp4_g16_blk" => Ok(Self::NVFP4_G16_BLOCK),
            "int3" | "int3_g32" => Ok(Self::INT3_SYM_G32),
            "int3_qjl" | "int3_g32_qjl" => Ok(Self::INT3_QJL_G32),
            other => Err(EngError::BadRequest(format!(
                "kv format: unknown format token {other:?}"
            ))),
        }
    }

    /// Returns `(primary_payload_bytes, secondary_payload_bytes)` for one plane of one layer for
    /// one position. Split-plane formats (`Int6` 4+2, `Int5` 4+1, `Int3Qjl` 3+qjl) expose their
    /// secondary bit-plane separately so aligned physical layouts avoid bit-straddling loads.
    pub(crate) fn split_plane_bytes(self, row: KvRowShape) -> Result<(u64, u64), EngError> {
        let elements = checked_mul2(row.heads_kv, row.head_dim)?;
        match self {
            Self::F16 | Self::Bf16 => Ok((checked_mul2(elements, 2)?, 0)),
            Self::F32 => Ok((checked_mul2(elements, 4)?, 0)),
            Self::Int8 { .. }
            | Self::Affine8 { .. }
            | Self::Fp8E4m3 { .. }
            | Self::MxFp8 { .. } => Ok((elements, 0)),
            Self::Int6 { .. } => {
                if !row.head_dim.is_multiple_of(4) {
                    return Err(EngError::BadRequest(format!(
                        "kv format: Int6 requires head_dim divisible by 4, got {}",
                        row.head_dim
                    )));
                }
                let lo4 = checked_mul2(row.heads_kv, row.head_dim / 2)?;
                let hi2 = checked_mul2(row.heads_kv, row.head_dim / 4)?;
                Ok((lo4, hi2))
            }
            Self::Int5 { .. } => {
                if !row.head_dim.is_multiple_of(8) {
                    return Err(EngError::BadRequest(format!(
                        "kv format: Int5 requires head_dim divisible by 8, got {}",
                        row.head_dim
                    )));
                }
                let lo4 = checked_mul2(row.heads_kv, row.head_dim / 2)?;
                let hi1 = checked_mul2(row.heads_kv, row.head_dim / 8)?;
                Ok((lo4, hi1))
            }
            Self::Int4 { .. } | Self::Int4Asym { .. } | Self::MxFp4 { .. } | Self::NvFp4 { .. } => {
                if !row.head_dim.is_multiple_of(2) {
                    return Err(EngError::BadRequest(format!(
                        "kv format: 4-bit format requires even head_dim, got {}",
                        row.head_dim
                    )));
                }
                Ok((checked_mul2(row.heads_kv, row.head_dim / 2)?, 0))
            }
            Self::Int3Qjl { qjl_bits, .. } => {
                if !row.head_dim.is_multiple_of(8) {
                    return Err(EngError::BadRequest(format!(
                        "kv format: Int3Qjl requires head_dim divisible by 8, got {}",
                        row.head_dim
                    )));
                }
                let base3 = checked_mul2(row.heads_kv, checked_mul2(row.head_dim / 8, 3)?)?;
                let qjl = checked_mul2(
                    row.heads_kv,
                    checked_mul2(row.head_dim / 8, u64::from(qjl_bits))?,
                )?;
                Ok((base3, qjl))
            }
        }
    }

    /// Payload bytes (the coded elements themselves) of one plane of one layer for one position,
    /// returning an error on overflow.
    pub(crate) fn payload_bytes(self, row: KvRowShape) -> Result<u64, EngError> {
        let (lo, hi) = self.split_plane_bytes(row)?;
        checked_add2(lo, hi)
    }

    /// Scale (or scale-and-bias / second-level global scale) bytes of one plane of one layer for
    /// one position: zero for the float forms. Returns an error on overflow, and a zero group is
    /// a `BadRequest`.
    pub(crate) fn scale_bytes(self, row: KvRowShape) -> Result<u64, EngError> {
        match self {
            Self::F16 | Self::F32 | Self::Bf16 => Ok(0),
            Self::Int8 { group, scale_bytes }
            | Self::Int6 { group, scale_bytes }
            | Self::Int5 { group, scale_bytes }
            | Self::Int4 { group, scale_bytes }
            | Self::Fp8E4m3 { group, scale_bytes }
            | Self::Int3Qjl {
                group, scale_bytes, ..
            } => {
                let span = group_span(group, row.head_dim)?;
                let groups = checked_mul2(row.heads_kv, row.head_dim / span)?;
                checked_mul2(groups, u64::from(scale_bytes))
            }
            Self::Affine8 { group, param_bytes } | Self::Int4Asym { group, param_bytes } => {
                let span = group_span(group, row.head_dim)?;
                let groups = checked_mul2(row.heads_kv, row.head_dim / span)?;
                checked_mul2(checked_mul2(groups, 2)?, u64::from(param_bytes))
            }
            Self::MxFp8 { group } | Self::MxFp4 { group } => {
                let span = group_span(group, row.head_dim)?;
                checked_mul2(row.heads_kv, row.head_dim / span)
            }
            Self::NvFp4 {
                group,
                global_scale_bytes,
            } => {
                let span = group_span(group, row.head_dim)?;
                let micro = checked_mul2(row.heads_kv, row.head_dim / span)?;
                let global = checked_mul2(row.heads_kv, u64::from(global_scale_bytes))?;
                checked_add2(micro, global)
            }
        }
    }

    /// Payload+scale bytes of one plane of one layer for one position, returning an error
    /// on overflow.
    pub(crate) fn plane_position_bytes(self, row: KvRowShape) -> Result<u64, EngError> {
        checked_add2(self.payload_bytes(row)?, self.scale_bytes(row)?)
    }

    /// Same, doubled for uniform K and V.
    pub(crate) fn layer_position_bytes(self, row: KvRowShape) -> Result<u64, EngError> {
        checked_mul2(self.plane_position_bytes(row)?, 2)
    }
}

/// Independent K and V plane representation paired with [`KvTransformMeta`].
/// Supports uniform formats (`F16`, `Int8G32`, `Int6G32`, `Int5G32`, `Int4G32`, `Int4G64`,
/// `Int4Asym`) as well as asymmetric K/V pairs (`K8V4_sym`, `K8V4_asym`, `K6V4_sym`) through one
/// shared contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(
    dead_code,
    reason = "Phase C independent K/V plane pair shared across policy, layout, and packed kernels"
)]
pub(crate) struct KvPlanePair {
    pub(crate) k: KvFormat,
    pub(crate) v: KvFormat,
    pub(crate) transform: KvTransformMeta,
}

#[allow(
    dead_code,
    reason = "Phase C independent K/V plane pair shared across policy, layout, and packed kernels"
)]
impl KvPlanePair {
    pub(crate) const F16: Self = Self::uniform(KvFormat::F16, KvTransformMeta::NONE);
    pub(crate) const INT8_G32: Self = Self::uniform(KvFormat::INT8_G32, KvTransformMeta::NONE);
    pub(crate) const INT4_SYM_G32: Self = Self::uniform(KvFormat::INT4_G32, KvTransformMeta::NONE);
    pub(crate) const INT4_SYM_G64: Self = Self::uniform(KvFormat::INT4_G64, KvTransformMeta::NONE);
    pub(crate) const INT6_SYM_G32: Self = Self::uniform(KvFormat::INT6_G32, KvTransformMeta::NONE);
    pub(crate) const INT5_SYM_G32: Self = Self::uniform(KvFormat::INT5_G32, KvTransformMeta::NONE);
    pub(crate) const K8V4_SYM_G32: Self = Self::asymmetric(
        KvFormat::INT8_G32,
        KvFormat::INT4_G32,
        KvTransformMeta::NONE,
    );

    pub(crate) const fn uniform(format: KvFormat, transform: KvTransformMeta) -> Self {
        Self {
            k: format,
            v: format,
            transform,
        }
    }

    pub(crate) const fn asymmetric(k: KvFormat, v: KvFormat, transform: KvTransformMeta) -> Self {
        Self { k, v, transform }
    }

    pub(crate) const fn is_lossy(self) -> bool {
        self.k.is_lossy() || self.v.is_lossy()
    }

    /// Short canonical format tag for `FIFI_STEP_KV_FORMAT`, diagnostics, and receipts.
    pub(crate) const fn spec_tag(self) -> &'static str {
        match (self.k, self.v) {
            (KvFormat::F16, KvFormat::F16) => "f16",
            (KvFormat::Bf16, KvFormat::Bf16) => "bf16",
            (KvFormat::F32, KvFormat::F32) => "f32",
            (KvFormat::INT8_G32, KvFormat::INT8_G32) => "int8_g32",
            (KvFormat::INT8_G64, KvFormat::INT8_G64) => "int8_g64",
            (KvFormat::INT6_G32, KvFormat::INT6_G32) => "int6_g32",
            (KvFormat::INT5_G32, KvFormat::INT5_G32) => "int5_g32",
            (KvFormat::INT4_G32, KvFormat::INT4_G32) => "int4_g32",
            (KvFormat::INT4_G64, KvFormat::INT4_G64) => "int4_g64",
            (KvFormat::INT4_ASYM_G32, KvFormat::INT4_ASYM_G32) => "int4_g32_asym",
            (KvFormat::INT8_G32, KvFormat::INT4_G32) => "k8v4_sym",
            (KvFormat::INT8_G32, KvFormat::INT4_ASYM_G32) => "k8v4_asym",
            (KvFormat::INT6_G32, KvFormat::INT4_G32) => "k6v4_sym",
            _ => "custom",
        }
    }

    pub(crate) fn layer_position_bytes(self, row: KvRowShape) -> Result<u64, EngError> {
        checked_add2(
            self.k.plane_position_bytes(row)?,
            self.v.plane_position_bytes(row)?,
        )
    }

    pub(crate) fn validate(self, row: KvRowShape) -> Result<(), EngError> {
        let _ = self.layer_position_bytes(row)?;
        self.transform
            .validate_for_formats(self.k, Some(self.v), row.head_dim)
    }

    pub(crate) fn canonical_label(self) -> String {
        let base = if self.k == self.v {
            self.k.canonical_name()
        } else {
            format!(
                "k:{},v:{}",
                self.k.canonical_name(),
                self.v.canonical_name()
            )
        };
        match self.transform.canonical_tag() {
            Some(tx) => format!("{base}+{tx}"),
            None => base,
        }
    }

    /// Parses a uniform format token, asymmetric shorthand (`k8v4`, `k8v4_sym`, `k8v4_asym`,
    /// `k6v4`), or explicit `k:<fmt>,v:<fmt>` specification.
    pub(crate) fn parse_spec(raw: &str) -> Result<Self, EngError> {
        let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "k8v4" | "k8v4_sym" => {
                return Ok(Self::asymmetric(
                    KvFormat::INT8_G32,
                    KvFormat::INT4_G32,
                    KvTransformMeta::NONE,
                ));
            }
            "k8v4_asym" => {
                return Ok(Self::asymmetric(
                    KvFormat::INT8_G32,
                    KvFormat::INT4_ASYM_G32,
                    KvTransformMeta::NONE,
                ));
            }
            "k6v4" | "k6v4_sym" => {
                return Ok(Self::asymmetric(
                    KvFormat::INT6_G32,
                    KvFormat::INT4_G32,
                    KvTransformMeta::NONE,
                ));
            }
            "int3_qjl" | "int3_g32_qjl" => {
                // TurboQuant QJL 1-bit inner-product residual applies to K only (128/256 B/pair).
                return Ok(Self::asymmetric(
                    KvFormat::INT3_QJL_G32,
                    KvFormat::INT3_SYM_G32,
                    KvTransformMeta::NONE,
                ));
            }
            _ => {}
        }
        if let Some((lhs, rhs)) = norm.split_once(',') {
            let k_tok = lhs.trim().strip_prefix("k:").ok_or_else(|| {
                EngError::BadRequest(format!("kv format: expected k:<fmt>,v:<fmt>, got {raw:?}"))
            })?;
            let v_tok = rhs.trim().strip_prefix("v:").ok_or_else(|| {
                EngError::BadRequest(format!("kv format: expected k:<fmt>,v:<fmt>, got {raw:?}"))
            })?;
            return Ok(Self::asymmetric(
                KvFormat::parse_token(k_tok)?,
                KvFormat::parse_token(v_tok)?,
                KvTransformMeta::NONE,
            ));
        }
        Ok(Self::uniform(
            KvFormat::parse_token(&norm)?,
            KvTransformMeta::NONE,
        ))
    }
}

/// The byte span of one group of an 8-bit arm. This function refuses zero and any head dimension
/// that does not divide into whole groups.
fn group_span(group: u32, head_dim: u64) -> Result<u64, EngError> {
    let span = u64::from(group);
    if span == 0 || !head_dim.is_multiple_of(span) {
        return Err(EngError::BadRequest(format!(
            "kv format: head_dim {head_dim} is not a multiple of the group {span}"
        )));
    }
    Ok(span)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three figures the families pin at the Flash-Next geometry (12 cached layers,
    /// 2 KV heads, 256 head dim, a 128-float indexer key over 4 positions): the F16
    /// position bytes, Int8 with its per-head f32 scales (one group the width of the
    /// head dimension), and the payload-only raw-element form the tier arithmetic maps
    /// 1-byte codes onto.
    #[test]
    fn the_pinned_family_figures_hold() {
        let row = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let indexer = 128 * 4 / 4;
        let f16 = KvFormat::F16.layer_position_bytes(row).unwrap();
        let int8 = KvFormat::Int8 {
            group: 256,
            scale_bytes: 4,
        }
        .layer_position_bytes(row)
        .unwrap();
        let payload_only = KvFormat::Int8 {
            group: 1,
            scale_bytes: 0,
        }
        .layer_position_bytes(row)
        .unwrap();
        assert_eq!(12 * (f16 + indexer), 26_112);
        assert_eq!(12 * (int8 + indexer), 14_016);
        assert_eq!(12 * (payload_only + indexer), 13_824);
    }

    /// A zero group is refused, not silently treated as one.
    #[test]
    fn a_zero_group_is_refused() {
        let row = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        assert!(
            KvFormat::Int8 {
                group: 0,
                scale_bytes: 4,
            }
            .scale_bytes(row)
            .is_err()
        );
        assert!(
            KvFormat::Affine8 {
                group: 0,
                param_bytes: 1,
            }
            .scale_bytes(row)
            .is_err()
        );
    }

    #[test]
    fn int4_g32_byte_counts_and_odd_head_dim_refusal() {
        let row = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let int4 = KvFormat::Int4 {
            group: 32,
            scale_bytes: 2,
        };
        assert_eq!(int4.payload_bytes(row).unwrap(), 256);
        assert_eq!(int4.scale_bytes(row).unwrap(), 32);
        assert_eq!(int4.plane_position_bytes(row).unwrap(), 288);
        assert_eq!(int4.layer_position_bytes(row).unwrap(), 576);
        assert!(
            int4.payload_bytes(KvRowShape {
                heads_kv: 2,
                head_dim: 255,
            })
            .is_err()
        );
        // Qwen3.6 (10 full layers) & Inkling 2 (8 global visits, 8 kv heads, head_dim 128)
        let int4_asym = KvFormat::Int4Asym {
            group: 32,
            param_bytes: 2,
        };
        assert_eq!(10 * int4.layer_position_bytes(row).unwrap(), 5_760);
        assert_eq!(10 * int4_asym.layer_position_bytes(row).unwrap(), 6_400);
        let inkling = KvRowShape {
            heads_kv: 8,
            head_dim: 128,
        };
        assert_eq!(8 * int4.layer_position_bytes(inkling).unwrap(), 9_216);
        assert_eq!(8 * int4_asym.layer_position_bytes(inkling).unwrap(), 10_240);
    }

    #[test]
    fn kv_transform_meta_defaults_parsing_validation_encoding_and_corruption() {
        assert_eq!(KvTransformMeta::default(), KvTransformMeta::NONE);
        assert!(KvTransformMeta::NONE.is_none());
        assert!(!KvTransformMeta::NONE.uses_hadamard());
        assert_eq!(
            KvTransformMeta::parse("none").unwrap(),
            KvTransformMeta::NONE
        );
        assert_eq!(
            KvTransformMeta::parse("q8_dh256").unwrap(),
            KvTransformMeta::FWHT_Q8_D256
        );
        assert_eq!(
            KvTransformMeta::parse("q8_dh128").unwrap(),
            KvTransformMeta::FWHT_Q8_D128
        );
        assert_eq!(
            KvTransformMeta::parse("q4_sym_plain").unwrap(),
            KvTransformMeta::RESEARCH_Q4_SYM_PLAIN
        );
        assert_eq!(
            KvTransformMeta::parse("q4_sym_dh256").unwrap(),
            KvTransformMeta::RESEARCH_Q4_SYM_DH256
        );
        assert_eq!(
            KvTransformMeta::parse("q4_sym_dh256_sink4").unwrap(),
            KvTransformMeta::RESEARCH_Q4_SYM_DH256_SINK4
        );
        assert_eq!(
            KvTransformMeta::parse("q4_asym_h256").unwrap(),
            KvTransformMeta::RESEARCH_Q4_ASYM_H256
        );
        assert!(KvTransformMeta::parse("bogus").is_err());

        // Plain Int4 carrier is distinct from NONE even with identity basis.
        assert!(!KvTransformMeta::RESEARCH_Q4_SYM_PLAIN.is_none());
        assert!(!KvTransformMeta::RESEARCH_Q4_SYM_PLAIN.uses_hadamard());
        assert_ne!(
            KvTransformMeta::NONE.encode_bytes(),
            KvTransformMeta::RESEARCH_Q4_SYM_PLAIN.encode_bytes()
        );
        assert_eq!(KvTransformMeta::NONE.canonical_tag(), None);
        assert!(
            KvTransformMeta::RESEARCH_Q4_SYM_PLAIN
                .canonical_tag()
                .is_some()
        );

        assert_eq!(
            KvTransformMeta::RESEARCH_Q4_SYM_DH256_SINK4.sink_tokens(),
            4
        );
        assert_eq!(KvTransformMeta::RESEARCH_Q4_SYM_DH256.sink_tokens(), 0);
        assert_eq!(KvTransformMeta::RESEARCH_Q4_ASYM_H256.layer_seed(0), 0);
        assert_ne!(KvTransformMeta::RESEARCH_Q4_SYM_DH256.layer_seed(0), 0);
        assert_ne!(
            KvTransformMeta::RESEARCH_Q4_SYM_DH256.layer_seed(0),
            KvTransformMeta::RESEARCH_Q4_SYM_DH256.layer_seed(1)
        );
        assert!(KvTransformMeta::FWHT_Q8_D256.uses_fused_kv8());
        assert!(KvTransformMeta::FWHT_Q8_D128.uses_fused_kv8());
        assert!(!KvTransformMeta::FWHT_Q8_D128_SINK4_F16.uses_fused_kv8());
        assert!(!KvTransformMeta::RESEARCH_Q4_SYM_DH256.uses_fused_kv8());

        // Format + head_dim validation rejects mismatched configurations.
        let int8_g32 = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        assert!(
            KvTransformMeta::FWHT_Q8_D256
                .validate_for_formats(int8_g32, Some(int8_g32), 256)
                .is_ok()
        );
        assert!(
            KvTransformMeta::FWHT_Q8_D256
                .validate_for_formats(int8_g32, Some(int8_g32), 128)
                .is_err()
        );
        assert!(
            KvTransformMeta::RESEARCH_Q4_SYM_DH256
                .validate_for_formats(KvFormat::F16, Some(KvFormat::F16), 256)
                .is_err()
        );
        assert!(
            KvTransformMeta::RESEARCH_Q4_ASYM_H256
                .validate_for_formats(int8_g32, Some(int8_g32), 256)
                .is_err()
        );
        assert!(
            KvTransformMeta::RESEARCH_Q4_ASYM_H256
                .validate_for_formats(KvFormat::F16, Some(KvFormat::F16), 256)
                .is_ok()
        );

        // Round-trip encode/decode and corruption rejection.
        for (tx, hd) in [
            (KvTransformMeta::NONE, 256u64),
            (KvTransformMeta::FWHT_Q8_D256, 256),
            (KvTransformMeta::FWHT_Q8_D128, 128),
            (KvTransformMeta::FWHT_Q8_D128_SINK4_F16, 128),
            (KvTransformMeta::RESEARCH_Q4_SYM_PLAIN, 256),
            (KvTransformMeta::RESEARCH_Q4_SYM_DH256_SINK4, 256),
            (KvTransformMeta::RESEARCH_Q4_ASYM_H256, 256),
        ] {
            let bytes = tx.encode_bytes();
            assert_eq!(KvTransformMeta::decode_bytes(&bytes, hd).unwrap(), tx);
        }
        let mut corrupt = KvTransformMeta::FWHT_Q8_D256.encode_bytes();
        corrupt[0] = 99;
        assert!(KvTransformMeta::decode_bytes(&corrupt, 256).is_err());

        let mut corrupt_repr = KvTransformMeta::FWHT_Q8_D256.encode_bytes();
        corrupt_repr[3] = 77;
        assert!(KvTransformMeta::decode_bytes(&corrupt_repr, 256).is_err());

        let mut corrupt_pad = KvTransformMeta::FWHT_Q8_D256.encode_bytes();
        corrupt_pad[6] = 1;
        assert!(KvTransformMeta::decode_bytes(&corrupt_pad, 256).is_err());

        let mut corrupt_salt = KvTransformMeta::NONE.encode_bytes();
        corrupt_salt[8] = 1;
        assert!(KvTransformMeta::decode_bytes(&corrupt_salt, 256).is_err());

        let mut corrupt_sink = KvTransformMeta::NONE.encode_bytes();
        corrupt_sink[2] = 1;
        assert!(KvTransformMeta::decode_bytes(&corrupt_sink, 256).is_err());

        // Geometry-aware structural resolution stays family-agnostic and fail-closed.
        assert_eq!(
            KvTransformMeta::for_head_dim(128),
            Some(KvTransformMeta::FWHT_Q8_D128)
        );
        assert_eq!(
            KvTransformMeta::for_head_dim(256),
            Some(KvTransformMeta::FWHT_Q8_D256)
        );
        assert_eq!(KvTransformMeta::for_head_dim(64), None);
        assert_eq!(
            KvTransformMeta::parse_for_geometry("FIFI_KV_HADAMARD", Some("1"), 128, false).unwrap(),
            KvTransformMeta::FWHT_Q8_D128
        );
        assert_eq!(
            KvTransformMeta::parse_for_geometry("FIFI_KV_HADAMARD", Some("1"), 256, false).unwrap(),
            KvTransformMeta::FWHT_Q8_D256
        );
        assert!(
            KvTransformMeta::parse_for_geometry("FIFI_KV_HADAMARD", Some("q8_dh256"), 128, false)
                .is_err()
        );
        assert!(
            KvTransformMeta::parse_for_geometry(
                "FIFI_KV_HADAMARD",
                Some("q4_sym_dh256"),
                256,
                false
            )
            .is_err()
        );
    }

    #[test]
    fn phase_c_format_and_plane_pair_byte_arithmetic_matches_verified_table() {
        let r128 = KvRowShape {
            heads_kv: 1,
            head_dim: 128,
        };
        let r256 = KvRowShape {
            heads_kv: 1,
            head_dim: 256,
        };
        let cases: &[(&str, u64, u64)] = &[
            ("f16", 512, 1024),
            ("int8_g32", 272, 544),
            ("int8_g64", 264, 528),
            ("int6_g32", 208, 416),
            ("k8v4_sym", 208, 416),
            ("k8v4_asym", 216, 432),
            ("int5_g32", 176, 352),
            ("k6v4_sym", 176, 352),
            ("int4_g32_asym", 160, 320),
            ("int4_g32", 144, 288),
            ("int4_g64", 136, 272),
            ("mxfp8_g32", 264, 528),
            ("mxfp4_g32", 136, 272),
            ("nvfp4_g16_row", 152, 296),
            ("nvfp4_g16_blk", 144, 288),
            ("int3_g32", 112, 224),
            ("int3_g32_qjl", 128, 256),
        ];
        for &(spec, exp128, exp256) in cases {
            let pair = KvPlanePair::parse_spec(spec).unwrap_or_else(|e| panic!("{spec}: {e:?}"));
            assert_eq!(
                pair.layer_position_bytes(r128).unwrap(),
                exp128,
                "{spec} d=128"
            );
            assert_eq!(
                pair.layer_position_bytes(r256).unwrap(),
                exp256,
                "{spec} d=256"
            );
        }
        // Explicit independent k/v syntax matches shorthand.
        let explicit_k8v4 = KvPlanePair::parse_spec("k:int8_g32,v:int4_g32_asym").unwrap();
        assert_eq!(explicit_k8v4, KvPlanePair::parse_spec("k8v4_asym").unwrap());
        // Split-plane breakdown checks for Int6 (4+2) and Int5 (4+1).
        assert_eq!(
            KvFormat::INT6_G32.split_plane_bytes(r256).unwrap(),
            (128, 64)
        );
        assert_eq!(
            KvFormat::INT5_G32.split_plane_bytes(r256).unwrap(),
            (128, 32)
        );
        // Invalid head_dim divisibility refused cleanly.
        assert!(
            KvFormat::INT6_G32
                .split_plane_bytes(KvRowShape {
                    heads_kv: 1,
                    head_dim: 130,
                })
                .is_err()
        );
        assert!(
            KvFormat::INT5_G32
                .split_plane_bytes(KvRowShape {
                    heads_kv: 1,
                    head_dim: 132,
                })
                .is_err()
        );
    }

    #[test]
    fn block_repr_desc_separates_numerical_allocated_backed_and_occupied_bytes() {
        let row = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let q8 = KvBlockReprDesc::derive(
            KvPlanePair::uniform(KvFormat::INT8_G32, KvTransformMeta::FWHT_Q8_D256),
            row,
            10,
            128,
            DEFAULT_PLANE_ALIGN,
        )
        .unwrap();
        let q4_s4 = KvBlockReprDesc::derive(
            KvPlanePair::uniform(KvFormat::INT4_G32, KvTransformMeta::FWHT_D256_SINK4_F16),
            row,
            10,
            128,
            DEFAULT_PLANE_ALIGN,
        )
        .unwrap();
        let q6 = KvBlockReprDesc::derive(
            KvPlanePair::uniform(KvFormat::INT6_G32, KvTransformMeta::FWHT_Q8_D256),
            row,
            10,
            128,
            DEFAULT_PLANE_ALIGN,
        )
        .unwrap();
        let nvfp4_blk = KvBlockReprDesc::derive(
            KvPlanePair::uniform(KvFormat::NVFP4_G16_BLOCK, KvTransformMeta::NONE),
            row,
            10,
            128,
            DEFAULT_PLANE_ALIGN,
        )
        .unwrap();

        // Exact block footprints for Qwen3.6 (10 global layers, 2 kv_heads, d=256, 128 tok/block):
        // Q8: 10 * 128 * 2 * 544 = 1_392_640 B; Q4: 10 * 128 * 2 * 288 = 737_280 B (-47.06%);
        // Q6: 10 * 128 * 2 * 416 = 1_064_960 B (-23.53%).
        assert_eq!(q8.numerical_bytes_per_block().unwrap(), 1_392_640);
        assert_eq!(q4_s4.numerical_bytes_per_block().unwrap(), 737_280);
        assert_eq!(q6.numerical_bytes_per_block().unwrap(), 1_064_960);
        assert_eq!(q6.k_plane.primary_payload_bytes, 128 * 2 * 128);
        assert_eq!(q6.k_plane.secondary_payload_bytes, 128 * 2 * 64);
        // Sink4 F16 sidecar is once per sequence across 10 visits: 10 * 4 * 2 * 1024 = 81_920 B.
        assert_eq!(q4_s4.sink_sidecar_bytes(), 81_920);
        // Block-amortized NVFP4 includes 4 B * heads_kv per plane per block.
        assert_eq!(nvfp4_blk.k_plane.block_global_scale_bytes, 8);
        assert_eq!(
            nvfp4_blk.numerical_bytes_per_block().unwrap(),
            737_280 + 10 * 2 * 8
        );

        // Runtime VMM granularity (e.g. 2 MiB) rounds vmm_backed_bytes cleanly while keeping
        // payload, metadata, padding, sidecar, and block_table strictly mutually exclusive.
        let vmm_gran = 2 * 1024 * 1024;
        let rep = q4_s4.footprint_report(8, 900, vmm_gran, 262_144).unwrap();
        assert_eq!(rep.numerical_bytes(), 8 * 737_280);
        assert_eq!(
            rep.numerical_payload_bytes
                + rep.metadata_bytes
                + rep.padding_bytes
                + rep.sidecar_bytes
                + rep.block_table_bytes,
            rep.allocated_bytes
        );
        assert_eq!(rep.sidecar_bytes, 81_920);
        assert_eq!(rep.block_table_bytes, 8 * 4);
        assert_eq!(rep.allocated_bytes, 8 * 737_280 + 81_920 + 8 * 4);
        assert_eq!(rep.vmm_backed_bytes % vmm_gran, 0);
        assert_eq!(
            rep.physically_backed_bytes,
            rep.vmm_backed_bytes + rep.block_table_bytes
        );
        assert!(rep.physically_backed_bytes >= rep.allocated_bytes);
        assert_eq!(rep.occupied_bytes, 10 * 900 * 2 * 288 + 81_920);
        assert_eq!(rep.workspace_bytes, 262_144);
        assert_eq!(q4_s4.storage_pages_per_block(4096).unwrap(), 180);

        // Delta 4: zero-live-token invariant + partial sink occupancy scaling + per-region VMM
        // rounding leaving SeparateFixedBuffer sidecars and block tables unrounded.
        let rep_zero = q4_s4.footprint_report(8, 0, vmm_gran, 0).unwrap();
        assert_eq!(rep_zero.occupied_bytes, 0);
        assert_eq!(rep_zero.sidecar_bytes, 81_920);
        let rep_sink2 = q4_s4.footprint_report(8, 2, vmm_gran, 0).unwrap();
        assert_eq!(rep_sink2.occupied_bytes, 10 * 2 * 2 * 288 + (81_920 / 2));

        let q4_sep = q4_s4.with_sidecar_placement(KvSidecarPlacement::SeparateFixedBuffer);
        let rep_20reg = q4_sep
            .footprint_report_with_regions(8, 900, vmm_gran, 20, 0)
            .unwrap();
        assert_eq!(rep_20reg.independent_vmm_regions, 20);
        assert_eq!(rep_20reg.vmm_backed_bytes, 20 * vmm_gran);
        assert_eq!(
            rep_20reg.estimated_vmm_stranded_bytes,
            20 * vmm_gran - 8 * 737_280
        );
        assert_eq!(
            rep_20reg.physically_backed_bytes,
            20 * vmm_gran + 81_920 + 8 * 4
        );

        // Delta 1 & Delta 5: numerical_repr_digest is invariant across addressing/stride/sidecar
        // placement/pinning, whereas binary_layout_digest distinguishes physical layout changes.
        assert_ne!(q8.repr_digest(), q4_s4.repr_digest());
        assert_ne!(q6.repr_digest(), q4_s4.repr_digest());
        assert_eq!(
            q4_s4.numerical_repr_digest(),
            q4_sep.numerical_repr_digest()
        );
        assert_ne!(q4_s4.binary_layout_digest(), q4_sep.binary_layout_digest());
        let q4_va = q4_s4
            .with_addressing(KvAddressingLayout::HeadMajorFixedVaStride {
                virtual_stride_rows: 32_768,
            })
            .unwrap();
        assert_eq!(q4_s4.numerical_repr_digest(), q4_va.numerical_repr_digest());
        assert_ne!(q4_s4.binary_layout_digest(), q4_va.binary_layout_digest());
        assert!(
            q4_s4
                .with_addressing(KvAddressingLayout::HeadMajorFixedVaStride {
                    virtual_stride_rows: 0,
                })
                .is_err()
        );
        let bounds = KvCapacityBounds {
            logical_capacity_tokens: 32_768,
            physical_backing_tokens: 4_096,
            address_stride_rows: 32_768,
            mapped_rows: 4_096,
            live_tokens: 900,
        };
        assert!(bounds.validate().is_ok());
        assert!(
            KvCapacityBounds {
                live_tokens: 4_097,
                ..bounds
            }
            .validate()
            .is_err()
        );

        // Delta 5: precision_pinned is session policy (does not alter either digest), and
        // versioned persisted digest checks migrate unambiguous V1 and fail closed otherwise.
        let q4_pinned = q4_s4.with_precision_pinned(true);
        assert_eq!(
            q4_pinned.numerical_repr_digest(),
            q4_s4.numerical_repr_digest()
        );
        assert_eq!(q4_pinned.repr_digest(), q4_s4.repr_digest());
        assert!(!q4_pinned.is_convertible());
        assert!(q4_s4.is_convertible());
        assert_eq!(q4_s4.disk_extent_bytes(4096).unwrap(), 180 * 4096);
        assert_eq!(q4_s4.gpu_align_bytes(), 16);

        let wire_v2 = q4_s4.encode_versioned_digest();
        let (ver, parsed) = parse_versioned_repr_digest(&wire_v2).unwrap();
        assert_eq!(ver, KvReprDigestVersion::V2);
        assert!(q4_s4.verify_persisted_repr_digest(ver, &parsed).is_ok());
        assert!(q8.verify_persisted_repr_digest(ver, &parsed).is_err());
        let legacy_v1 = q4_s4.legacy_v1_repr_digest().unwrap();
        assert!(
            q4_s4
                .verify_persisted_repr_digest(KvReprDigestVersion::V1, &legacy_v1)
                .is_ok()
        );
        // Non-legacy SeparateFixedBuffer layout refuses V1 migration fail-closed.
        assert!(q4_sep.legacy_v1_repr_digest().is_none());
        assert!(
            q4_sep
                .verify_persisted_repr_digest(KvReprDigestVersion::V1, &legacy_v1)
                .is_err()
        );
        // Unknown version byte and wrong length fail closed.
        let mut bad_ver = wire_v2;
        bad_ver[0] = 99;
        assert!(parse_versioned_repr_digest(&bad_ver).is_err());
        assert!(parse_versioned_repr_digest(&wire_v2[..32]).is_err());

        // Delta 2: asymmetric K8V4 and split-plane Int6 emit exact typed sub-planes.
        let k8v4 = KvBlockReprDesc::derive(
            KvPlanePair::asymmetric(
                KvFormat::INT8_G32,
                KvFormat::INT4_G32,
                KvTransformMeta::FWHT_Q8_D256,
            ),
            row,
            10,
            128,
            DEFAULT_PLANE_ALIGN,
        )
        .unwrap();
        assert!(!k8v4.is_single_plane());
        assert!(k8v4.plane_pair().is_some());
        assert_ne!(
            k8v4.k_plane.aligned_bytes,
            k8v4.v_plane.unwrap().aligned_bytes
        );
        let k8v4_sub = k8v4.subplanes_per_visit();
        assert_eq!(k8v4_sub.len(), 4);
        assert_eq!(k8v4_sub[0].role, KvPlaneRole::KeyPayload);
        assert_eq!(k8v4_sub[1].role, KvPlaneRole::KeyScaleOrMeta);
        assert_eq!(k8v4_sub[2].role, KvPlaneRole::ValuePayload);
        assert_eq!(k8v4_sub[3].role, KvPlaneRole::ValueScaleOrMeta);
        assert_eq!(q6.subplanes_per_visit().len(), 6);
        assert_eq!(nvfp4_blk.subplanes_per_visit().len(), 6);

        // Delta 2: single-plane MLA latent state and QSA sparse index keys (v_format = None,
        // v_plane = None, QSA ratio scaling and validation).
        let mla = KvBlockReprDesc::derive_mla_latent(
            KvFormat::F16,
            KvTransformMeta::NONE,
            KvRowShape {
                heads_kv: 1,
                head_dim: 576,
            },
            32,
            128,
            DEFAULT_PLANE_ALIGN,
        )
        .unwrap();
        assert_eq!(mla.kind, KvBlockKind::MlaLatent);
        assert!(mla.is_single_plane());
        assert!(mla.v_format.is_none());
        assert!(mla.plane_pair().is_none());
        assert_eq!(mla.provenance, KvReprProvenance::CanonicalExact);
        assert_eq!(mla.numerical_bytes_per_block().unwrap(), 32 * 128 * 576 * 2);
        let mla_sub = mla.subplanes_per_visit();
        assert_eq!(mla_sub.len(), 1);
        assert_eq!(mla_sub[0].role, KvPlaneRole::LatentPayload);

        assert!(
            KvBlockReprDesc::derive_qsa_index(
                KvFormat::INT8_G32,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: 128,
                },
                10,
                32,
                0,
                DEFAULT_PLANE_ALIGN,
            )
            .is_err()
        );
        let qsa_r4 = KvBlockReprDesc::derive_qsa_index(
            KvFormat::INT8_G32,
            KvRowShape {
                heads_kv: 1,
                head_dim: 128,
            },
            10,
            32,
            4,
            DEFAULT_PLANE_ALIGN,
        )
        .unwrap();
        let qsa_r8 = KvBlockReprDesc::derive_qsa_index(
            KvFormat::INT8_G32,
            KvRowShape {
                heads_kv: 1,
                head_dim: 128,
            },
            10,
            32,
            8,
            DEFAULT_PLANE_ALIGN,
        )
        .unwrap();
        assert_eq!(qsa_r4.kind, KvBlockKind::QsaIndex { ratio: 4 });
        assert!(qsa_r4.is_single_plane());
        assert!(qsa_r4.v_format.is_none());
        assert!(qsa_r4.plane_pair().is_none());
        assert_eq!(qsa_r4.effective_live_rows(0), 0);
        assert_eq!(qsa_r4.effective_live_rows(13), 4);
        let qsa_rep = qsa_r4.footprint_report(2, 13, 4096, 0).unwrap();
        // 10 visits * 4 pooled rows * (128 + 8) B = 5,440 B (not 13x over-counted!).
        assert_eq!(qsa_rep.occupied_bytes, 10 * 4 * 136);
        assert_ne!(
            qsa_r4.numerical_repr_digest(),
            qsa_r8.numerical_repr_digest()
        );
        assert_ne!(mla.repr_digest(), qsa_r4.repr_digest());
        let qsa_sub = qsa_r4.subplanes_per_visit();
        assert_eq!(qsa_sub.len(), 2);
        assert_eq!(qsa_sub[0].role, KvPlaneRole::SparseIndexPayload);
        assert_eq!(qsa_sub[1].role, KvPlaneRole::SparseIndexScale);

        // Delta 3: StandalonePlaneSubregions parity across PreserveF16, PreserveInt8, and NvFp4.
        let sub_f16_sink = crate::family::step::layout::standalone_plane_subregions(
            KvFormat::INT4_G32,
            KvTransformMeta::FWHT_D256_SINK4_F16,
            row,
            128,
        )
        .unwrap();
        assert_eq!(sub_f16_sink.lo_bytes, q4_s4.k_plane.primary_payload_bytes);
        assert_eq!(sub_f16_sink.scales_offset, q4_s4.k_plane.scale_offset);
        assert_eq!(sub_f16_sink.sink_bytes, 4 * 2 * 256 * 2);
        let tx_int8_sink = KvTransformMeta {
            sink: KvSinkPolicy::PreserveInt8 { tokens: 4 },
            ..KvTransformMeta::FWHT_Q8_D256
        };
        let sub_i8_sink = crate::family::step::layout::standalone_plane_subregions(
            KvFormat::INT4_G32,
            tx_int8_sink,
            row,
            128,
        )
        .unwrap();
        assert_eq!(sub_i8_sink.sink_bytes, 4 * 544);
        let sub_nvfp4 = crate::family::step::layout::standalone_plane_subregions(
            KvFormat::NVFP4_G16_BLOCK,
            KvTransformMeta::NONE,
            row,
            128,
        )
        .unwrap();
        assert_eq!(sub_nvfp4.block_global_scale_bytes, 8);
        assert_eq!(
            sub_nvfp4.block_global_scale_offset,
            nvfp4_blk.k_plane.block_global_scale_offset
        );

        // Delta 4 + C1 VMM substrate: footprint_report_for_vmm uses runtime driver granularity
        // from VmmDeviceCapabilities (never hardcoded 2 MiB) and fails closed when unsupported.
        let dev_ref = crate::kernels::vmm_core::unknown_device_ref();
        let vmm_4m = crate::kernels::vmm_core::VmmDeviceCapabilities::evaluate(
            0,
            &dev_ref,
            false,
            crate::kernels::vmm_core::VmmProbeSnapshot {
                supported: true,
                min_granularity: 2 << 20,
                recommended_granularity: 4 << 20,
                refusal_hint: None,
            },
        );
        let vmm_rep = q4_sep
            .footprint_report_for_vmm_with_regions(8, 900, &vmm_4m, 2, 262_144)
            .unwrap();
        assert_eq!(vmm_rep.vmm_backed_bytes % (4 << 20), 0);
        assert_eq!(vmm_rep.vmm_backed_bytes, 2 * (4 << 20));
        assert_eq!(
            vmm_rep.physically_backed_bytes,
            2 * (4 << 20) + 81_920 + 8 * 4
        );

        let vmm_uma = crate::kernels::vmm_core::VmmDeviceCapabilities::evaluate(
            0,
            &dev_ref,
            true,
            crate::kernels::vmm_core::VmmProbeSnapshot {
                supported: true,
                min_granularity: 2 << 20,
                recommended_granularity: 2 << 20,
                refusal_hint: None,
            },
        );
        assert!(q4_s4.footprint_report_for_vmm(8, 900, &vmm_uma, 0).is_err());
        // Checked overflow, addressing consistency, zero-block VMM, O(1) huge-region, and
        // non-power-of-two alignment checks.
        assert!(q4_s4.footprint_report(usize::MAX, 0, vmm_gran, 0).is_err());
        assert!(q4_s4.storage_pages_per_block(3000).is_err());
        assert!(
            q4_s4
                .with_addressing(KvAddressingLayout::BlockMajorSlab { block_tokens: 64 })
                .is_err()
        );
        let rep_zero_blk = q4_s4
            .footprint_report_with_regions(0, 0, vmm_gran, 20, 0)
            .unwrap();
        assert_eq!(rep_zero_blk.vmm_backed_bytes, 0);
        assert_eq!(rep_zero_blk.physically_backed_bytes, 81_920);
        let rep_o1 = q4_s4
            .footprint_report_with_regions(8, 900, vmm_gran, 1_000_000_000, 0)
            .unwrap();
        assert_eq!(rep_o1.vmm_backed_bytes, (8 * 737_280 + 81_920) * vmm_gran);
        assert!(
            KvBlockReprDesc::derive(
                KvPlanePair::uniform(KvFormat::F16, KvTransformMeta::NONE),
                row,
                10,
                usize::MAX / 2,
                DEFAULT_PLANE_ALIGN,
            )
            .is_err()
        );

        // Delta 6 + landed Contract A (5a306f5097): 1:1 mapping from mutually exclusive
        // KvStorageFootprintReport fields into PooledKvVmmTelemetryInput.
        let telemetry = crate::family::mem::resource_ledger::PooledKvVmmTelemetryInput {
            domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
            owner: None,
            logical_ceiling_bytes: rep_20reg.allocated_bytes as u64,
            occupied_bytes: rep_20reg.occupied_bytes as u64,
            sidecar_bytes: rep_20reg.sidecar_bytes as u64,
            padding_bytes: rep_20reg.padding_bytes as u64,
            shared_bytes: 0,
            reclaimable_bytes: 0,
            live_bytes: None,
            transient_peak_bytes: rep_20reg.workspace_bytes as u64,
            recurrent_backed_bytes: 0,
            recurrent_logical_bytes: 0,
            recurrent_reclaimable_bytes: 0,
        };
        assert_eq!(telemetry.sidecar_bytes, 81_920);
        assert_eq!(telemetry.padding_bytes, rep_20reg.padding_bytes as u64);
        assert_eq!(telemetry.occupied_bytes, rep_20reg.occupied_bytes as u64);
    }

    #[test]
    fn precision_policy_enforces_pinning_presets_qualification_and_fallbacks() {
        let f16_pair = KvPlanePair::uniform(KvFormat::F16, KvTransformMeta::NONE);
        let q8_pair = KvPlanePair::uniform(KvFormat::INT8_G32, KvTransformMeta::FWHT_Q8_D256);
        let q4_pair =
            KvPlanePair::uniform(KvFormat::INT4_G32, KvTransformMeta::FWHT_D256_SINK4_F16);
        let cands = [
            KvCandidateCapability {
                pair: f16_pair,
                caps: KvCapabilityTriad {
                    can_store: true,
                    can_convert_and_consume: true,
                    has_native_arithmetic: true,
                },
                qualification: KvQualificationScope::Reference,
                bytes_per_position: 20_480,
                perf_rank: 1,
                quality_rank: 0,
                unavailable_reason: KvFallbackReason::None,
            },
            KvCandidateCapability {
                pair: q8_pair,
                caps: KvCapabilityTriad {
                    can_store: true,
                    can_convert_and_consume: true,
                    has_native_arithmetic: false,
                },
                qualification: KvQualificationScope::QualifiedAutomatic,
                bytes_per_position: 10_880,
                perf_rank: 0,
                quality_rank: 1,
                unavailable_reason: KvFallbackReason::None,
            },
            KvCandidateCapability {
                pair: q4_pair,
                caps: KvCapabilityTriad {
                    can_store: true,
                    can_convert_and_consume: true,
                    has_native_arithmetic: false,
                },
                qualification: KvQualificationScope::Experimental,
                bytes_per_position: 5_760,
                perf_rank: 2,
                quality_rank: 2,
                unavailable_reason: KvFallbackReason::None,
            },
        ];

        // MaxQuality pins lossless F16 and refuses silent downgrade when VRAM is tight.
        let max_q = KvPrecisionPolicy::from_preset(KvPrecisionPreset::MaxQuality);
        let ok = max_q.resolve(&cands, 100, Some(3_000_000), false).unwrap();
        assert_eq!(ok.effective, f16_pair);
        assert!(max_q.resolve(&cands, 100, Some(1_500_000), false).is_err());

        // Pinned explicit F16 refuses silent downgrade with actionable MemoryPlan error.
        let pin_f16 = KvPrecisionPolicy::parse("pin:f16").unwrap();
        assert!(
            pin_f16
                .resolve(&cands, 100, Some(1_500_000), false)
                .is_err()
        );

        // Quality preset prefers F16 when it fits, falls back to qualified Int8G32 with explicit
        // ResourceConstraint reason when F16 exceeds budget, and never auto-picks Experimental Q4.
        let qual = KvPrecisionPolicy::from_preset(KvPrecisionPreset::Quality);
        let res = qual.resolve(&cands, 100, Some(1_500_000), false).unwrap();
        assert_eq!(res.effective, q8_pair);
        assert_eq!(res.fallback_reason, KvFallbackReason::ResourceConstraint);
        assert!(qual.resolve(&cands, 100, Some(700_000), false).is_err());

        // Experimental Q4 requires explicit selection + allow_experimental_opt_in=true.
        let exp_q4 = KvPrecisionPolicy::explicit_pinned(q4_pair);
        assert!(exp_q4.resolve(&cands, 100, Some(700_000), false).is_err());
        let exp_ok = exp_q4.resolve(&cands, 100, Some(700_000), true).unwrap();
        assert_eq!(exp_ok.effective, q4_pair);
        assert_eq!(exp_ok.qualification, KvQualificationScope::Experimental);
    }

    #[test]
    fn page_aligned_block_token_selection_and_digests() {
        let single_f16 = KvRowShape {
            heads_kv: 1,
            head_dim: 128,
        };
        let p_f16 = KvBlockReprDesc::select_page_aligned_single_block_tokens(
            KvFormat::F16,
            single_f16,
            1,
            4096,
            16,
            128,
        )
        .unwrap();
        assert_eq!(p_f16.block_tokens, 16);
        assert_eq!(p_f16.payload_bytes, 4096);
        assert_eq!(p_f16.disk_extent_bytes, 4096);
        assert_eq!(p_f16.storage_pages, 1);
        assert_eq!(p_f16.padding_bytes, 0);
        assert!(p_f16.is_page_exact());

        let single_fp8 = KvRowShape {
            heads_kv: 1,
            head_dim: 256,
        };
        let p_fp8 = KvBlockReprDesc::select_page_aligned_single_block_tokens(
            KvFormat::Fp8E4m3 {
                group: 256,
                scale_bytes: 0,
            },
            single_fp8,
            1,
            4096,
            16,
            128,
        )
        .unwrap();
        assert_eq!(p_fp8.block_tokens, 16);
        assert_eq!(p_fp8.payload_bytes, 4096);
        assert_eq!(p_fp8.storage_pages, 1);
        assert!(p_fp8.is_page_exact());

        let q36_row = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let p_q8 = KvBlockReprDesc::select_page_aligned_dual_block_tokens(
            KvPlanePair::INT8_G32,
            q36_row,
            1,
            4096,
            16,
            128,
        )
        .unwrap();
        assert_eq!(p_q8.block_tokens, 64);
        assert_eq!(p_q8.payload_bytes, 69_632);
        assert_eq!(p_q8.disk_extent_bytes, 69_632);
        assert_eq!(p_q8.storage_pages, 17);
        assert_eq!(p_q8.padding_bytes, 0);
        assert!(p_q8.is_page_exact());

        // Non-exact fallback picks 32 (2048/36864 = 5.56% padding) over 16 (3072/20480 = 15%).
        let p_fallback = KvBlockReprDesc::select_page_aligned_dual_block_tokens(
            KvPlanePair::INT8_G32,
            q36_row,
            1,
            4096,
            16,
            32,
        )
        .unwrap();
        assert_eq!(p_fallback.block_tokens, 32);
        assert_eq!(p_fallback.payload_bytes, 34_816);
        assert_eq!(p_fallback.disk_extent_bytes, 36_864);
        assert_eq!(p_fallback.storage_pages, 9);
        assert_eq!(p_fallback.padding_bytes, 2_048);
        assert!(!p_fallback.is_page_exact());

        let d128_row = KvRowShape {
            heads_kv: 2,
            head_dim: 128,
        };
        let p_dual_f16 = KvBlockReprDesc::select_page_aligned_dual_block_tokens(
            KvPlanePair::F16,
            d128_row,
            1,
            4096,
            16,
            128,
        )
        .unwrap();
        assert_eq!(p_dual_f16.block_tokens, 16);
        assert_eq!(p_dual_f16.payload_bytes, 16_384);
        assert_eq!(p_dual_f16.storage_pages, 4);
        assert!(p_dual_f16.is_page_exact());

        // Reject invalid alignment bounds and attend_slots.
        for (page, min_bt, max_bt, slots) in [
            (0, 16, 128, 1),
            (3000, 16, 128, 1),
            (4096, 0, 128, 1),
            (4096, 32, 16, 1),
            (4096, 24, 128, 1),
            (4096, 16, 128, 0),
        ] {
            assert!(
                KvBlockReprDesc::select_page_aligned_dual_block_tokens(
                    KvPlanePair::INT8_G32,
                    q36_row,
                    slots,
                    page,
                    min_bt,
                    max_bt,
                )
                .is_err()
            );
        }

        // Numerical identity stays invariant across block sizes; binary layout digest changes.
        let r16 = KvBlockReprDesc::derive(KvPlanePair::INT8_G32, q36_row, 1, 16, 1).unwrap();
        let r64 = KvBlockReprDesc::derive(KvPlanePair::INT8_G32, q36_row, 1, 64, 1).unwrap();
        let r128 = KvBlockReprDesc::derive(KvPlanePair::INT8_G32, q36_row, 1, 128, 1).unwrap();
        assert_eq!(r16.numerical_repr_digest(), r64.numerical_repr_digest());
        assert_eq!(r64.numerical_repr_digest(), r128.numerical_repr_digest());
        assert_ne!(r16.binary_layout_digest(), r64.binary_layout_digest());
        assert_ne!(r64.binary_layout_digest(), r128.binary_layout_digest());
        assert_eq!(r16.storage_padding_bytes(4096).unwrap(), 3_072);
        assert!(!r16.is_storage_page_aligned(4096).unwrap());
        assert!(r64.is_storage_page_aligned(4096).unwrap());
        assert!(r128.is_storage_page_aligned(4096).unwrap());

        // Block-amortized global scales (NvFp4 global_scale_bytes=0) must be included in extent math.
        let nvfp4_blk_pair = KvPlanePair::uniform(KvFormat::NVFP4_G16_BLOCK, KvTransformMeta::NONE);
        let p_nvfp4 = KvBlockReprDesc::select_page_aligned_dual_block_tokens(
            nvfp4_blk_pair,
            q36_row,
            1,
            4096,
            16,
            16,
        )
        .unwrap();
        assert_eq!(p_nvfp4.payload_bytes, 9_232);
        assert_eq!(p_nvfp4.padding_bytes, 3_056);
        assert!(!p_nvfp4.is_page_exact());
    }
}
