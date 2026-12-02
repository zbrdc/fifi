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

/// Opt-in basis transform and sub-byte quantization mode applied to cached K/V planes.
///
/// Defaults to [`Self::None`] everywhere until live hardware quality, memory safety,
/// persistence, and serving performance gates pass. Part of `StateIdentity` so
/// snapshots from incompatible transform bases fail closed on import.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[allow(
    dead_code,
    reason = "shared KV transform contract across CUDA qualification, Inkling, and persistence"
)]
pub(crate) enum KvTransform {
    /// Identity basis (standard unrotated Fp16 / Int8G32 KV cache).
    #[default]
    None,
    /// Post-RoPE / relative-attention randomized Sylvester Walsh-Hadamard (`D*H_d`) over Int8G32.
    Int8DH256,
    /// Unrotated symmetric Int4G32 (`[-7..7]`) ablation over Int8G32 carrier planes.
    Int4SymPlain,
    /// Randomized Walsh-Hadamard (`D*H_d`) + symmetric Int4G32 (`[-7..7]`).
    Int4SymDH256,
    /// Same as [`Self::Int4SymDH256`] with attention sinks (`pos < 4`) kept at Int8G32.
    Int4SymDH256Sink4,
    /// Walsh-Hadamard (`H_d`) + asymmetric Int4G32 (`[0..15]`, fp16 scale + min).
    Int4AsymH256,
}

#[allow(
    dead_code,
    reason = "shared KV transform contract across CUDA qualification, Inkling, and persistence"
)]
impl KvTransform {
    /// Strict parser for explicit opt-in qualification switches; unknown names fail closed.
    pub(crate) fn parse(raw: &str) -> Result<Self, EngError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "off" | "0" => Ok(Self::None),
            "1" | "dh256" | "q8_dh256" | "int8_dh256" => Ok(Self::Int8DH256),
            "q4_sym_plain" | "int4_sym_plain" => Ok(Self::Int4SymPlain),
            "q4_sym_dh256" | "int4_sym_dh256" => Ok(Self::Int4SymDH256),
            "q4_sym_dh256_sink4" | "int4_sym_dh256_sink4" => Ok(Self::Int4SymDH256Sink4),
            "q4_asym_h256" | "int4_asym_h256" => Ok(Self::Int4AsymH256),
            other => Err(EngError::BadRequest(format!(
                "kv transform: unknown mode {other:?}; expected none, q8_dh256, q4_sym_plain, \
                 q4_sym_dh256, q4_sym_dh256_sink4, or q4_asym_h256"
            ))),
        }
    }

    /// Stable persistence / state-identity tag.
    pub(crate) const fn tag(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Int8DH256 => "q8-dh256-v1",
            Self::Int4SymPlain => "q4-sym-plain-v1",
            Self::Int4SymDH256 => "q4-sym-dh256-v1",
            Self::Int4SymDH256Sink4 => "q4-sym-dh256-sink4-v1",
            Self::Int4AsymH256 => "q4-asym-h256-v1",
        }
    }

    /// True when Q, K, V are rotated into the Walsh-Hadamard basis and O must be inverted before gating.
    pub(crate) const fn uses_hadamard(self) -> bool {
        !matches!(self, Self::None | Self::Int4SymPlain)
    }

    /// True when the fused zero-extra-launch KV8 (`kv8_append_hadamard` + `attn_decode_q8_hadamard`)
    /// execution path serves this transform.
    pub(crate) const fn uses_fused_kv8(self) -> bool {
        matches!(self, Self::Int8DH256)
    }

    /// True when K and V use symmetric Int4 quantization over Int8G32 carrier planes.
    pub(crate) const fn is_int4_sym(self) -> bool {
        matches!(
            self,
            Self::Int4SymPlain | Self::Int4SymDH256 | Self::Int4SymDH256Sink4
        )
    }

    /// True when K and V use asymmetric Int4 (`[0..15]`, fp16 scale + min) over Fp16 planes.
    pub(crate) const fn is_int4_asym(self) -> bool {
        matches!(self, Self::Int4AsymH256)
    }

    /// Number of leading sink positions preserved at full Int8G32 precision (`0` when disabled).
    pub(crate) const fn sink_tokens(self) -> usize {
        match self {
            Self::Int4SymDH256Sink4 => 4,
            _ => 0,
        }
    }

    /// Deterministic SplitMix64 seed for layer `layer_ordinal`'s Rademacher diagonal `D_l`.
    /// Returns `0` (`D = I`, plain `H_d`) for [`Self::Int4AsymH256`] and unrotated modes.
    pub(crate) const fn layer_seed(self, layer_ordinal: usize) -> u64 {
        match self {
            Self::Int8DH256 | Self::Int4SymDH256 | Self::Int4SymDH256Sink4 => {
                let mix = (layer_ordinal as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                (0x517c_c1b7_2722_0a95 ^ mix) | 1
            }
            Self::None | Self::Int4SymPlain | Self::Int4AsymH256 => 0,
        }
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
    fn kv_transform_defaults_parsing_and_layer_seeds() {
        assert_eq!(KvTransform::default(), KvTransform::None);
        assert!(!KvTransform::None.uses_hadamard());
        assert_eq!(KvTransform::parse("none").unwrap(), KvTransform::None);
        assert_eq!(
            KvTransform::parse("q8_dh256").unwrap(),
            KvTransform::Int8DH256
        );
        assert_eq!(
            KvTransform::parse("q4_sym_plain").unwrap(),
            KvTransform::Int4SymPlain
        );
        assert_eq!(
            KvTransform::parse("q4_sym_dh256").unwrap(),
            KvTransform::Int4SymDH256
        );
        assert_eq!(
            KvTransform::parse("q4_sym_dh256_sink4").unwrap(),
            KvTransform::Int4SymDH256Sink4
        );
        assert_eq!(
            KvTransform::parse("q4_asym_h256").unwrap(),
            KvTransform::Int4AsymH256
        );
        assert!(KvTransform::parse("bogus").is_err());

        assert_eq!(KvTransform::Int4SymDH256Sink4.sink_tokens(), 4);
        assert_eq!(KvTransform::Int4SymDH256.sink_tokens(), 0);
        assert_eq!(KvTransform::Int4AsymH256.layer_seed(0), 0);
        assert_ne!(KvTransform::Int4SymDH256.layer_seed(0), 0);
        assert_ne!(
            KvTransform::Int4SymDH256.layer_seed(0),
            KvTransform::Int4SymDH256.layer_seed(1)
        );
    }
}
