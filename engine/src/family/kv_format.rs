//! The shared K/V byte arithmetic: one format type that states, per plane and per layer,
//! what one cache position costs. The families keep their own enums, parsers and
//! allocation layouts; this module carries only the numbers, so every family that maps
//! its format onto this type computes the same bytes from the same shape.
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
//! `{ group: 64, param_bytes: 1 }`-style coincidences; the affine form carries a scale
//! AND a bias per group, so `param_bytes` counts one of the two.

use crate::EngError;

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

    /// Deterministic non-zero layer seed for `layer_ordinal` (`0` when `Self::None`).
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

    /// Structural Hadamard native Int8 preset for a given `head_dim`, when implemented.
    pub(crate) const fn for_head_dim(head_dim: u64) -> Option<Self> {
        match head_dim {
            128 => Some(Self::FWHT_Q8_D128),
            256 => Some(Self::FWHT_Q8_D256),
            _ => None,
        }
    }

    /// Strict parser for explicit opt-in switches; unknown names fail closed.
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

    /// Appends a persisted disk-namespace transform suffix whenever `tx` is active.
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

    /// Fixed 16-byte little-endian canonical encoding for chunk namespaces and snapshot checks.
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

    /// Canonical snapshot label fragment (`None` when [`Self::NONE`] so legacy descriptors stay unchanged).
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvFormat {
    /// 2-byte elements, no scales.
    F16,
    /// 4-byte elements, no scales.
    F32,
    /// 2-byte elements with reduced mantissa (bfloat16); same payload size as F16.
    Bf16,
    /// 1-byte codes, `scale_bytes` of scale per group of `group` elements.
    Int8 { group: u32, scale_bytes: u32 },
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

impl KvFormat {
    /// Payload bytes (the coded elements themselves) of one plane of one layer for one
    /// position, checked.
    pub(crate) fn payload_bytes(self, row: KvRowShape) -> Result<u64, EngError> {
        let elements = checked_mul2(row.heads_kv, row.head_dim)?;
        match self {
            Self::F16 | Self::Bf16 => checked_mul2(elements, 2),
            Self::F32 => checked_mul2(elements, 4),
            Self::Int8 { .. } | Self::Affine8 { .. } => Ok(elements),
            Self::Int4 { .. } | Self::Int4Asym { .. } => {
                if !row.head_dim.is_multiple_of(2) {
                    return Err(EngError::BadRequest(format!(
                        "kv format: Int4 requires even head_dim, got {}",
                        row.head_dim
                    )));
                }
                checked_mul2(row.heads_kv, row.head_dim / 2)
            }
        }
    }

    /// Scale (or scale-and-bias) bytes of one plane of one layer for one position:
    /// zero for the float forms. Checked, and a zero group is a `BadRequest`.
    pub(crate) fn scale_bytes(self, row: KvRowShape) -> Result<u64, EngError> {
        match self {
            Self::F16 | Self::F32 | Self::Bf16 => Ok(0),
            Self::Int8 { group, scale_bytes } | Self::Int4 { group, scale_bytes } => {
                let span = group_span(group, row.head_dim)?;
                let groups = checked_mul2(row.heads_kv, row.head_dim / span)?;
                checked_mul2(groups, u64::from(scale_bytes))
            }
            Self::Affine8 { group, param_bytes } | Self::Int4Asym { group, param_bytes } => {
                let span = group_span(group, row.head_dim)?;
                let groups = checked_mul2(row.heads_kv, row.head_dim / span)?;
                checked_mul2(checked_mul2(groups, 2)?, u64::from(param_bytes))
            }
        }
    }

    /// Payload+scale bytes of one plane of one layer for one position, checked.
    pub(crate) fn plane_position_bytes(self, row: KvRowShape) -> Result<u64, EngError> {
        checked_add2(self.payload_bytes(row)?, self.scale_bytes(row)?)
    }

    /// Same, doubled for K and V.
    pub(crate) fn layer_position_bytes(self, row: KvRowShape) -> Result<u64, EngError> {
        checked_mul2(self.plane_position_bytes(row)?, 2)
    }
}

/// The byte span of one group of an 8-bit arm: refused at zero and when the head
/// dimension does not divide into whole groups.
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
}
