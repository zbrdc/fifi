#[cfg(test)]
pub(crate) mod attention_reference;
#[cfg(test)]
pub(crate) mod donor_zone;
#[cfg(test)]
pub(crate) mod gdn_reference;

#[cfg(test)]
mod evaluate_wall;

// Native callers consume the checks; portable builds compile them for unit tests only.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) mod compile_key;
pub(crate) mod cpu_pool;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
mod elementwise;
pub mod expert_cpu;
pub mod expert_cpu_any;
pub mod expert_cpu_avx2;
pub mod expert_cpu_q8g;
pub mod expert_cpu_q8k;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
mod gated_delta;
pub(crate) mod kv8_cpu_attn;
mod kv8_cpu_attn_avx512;
mod packed;
pub(crate) mod portable_exp;
mod rope;
// The CUDA sampler will consume the request encoding; until then
// portable builds compile it for unit tests only.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) mod sample_canon;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
mod shape;

pub mod decision;
pub mod f8;
pub mod nvfp4;
pub mod nvfp4_cpu;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) mod row_launches;
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(
        dead_code,
        reason = "CUDA blocking sync paths enforce sync_guard; Metal and future backends adopt it incrementally"
    )
)]
pub(crate) mod sync_guard;
pub(crate) mod vmm_core;

/// Device arena placement alignment: every packed tensor region starts at a
/// multiple of this. Defined here, above the backend trees, because
/// host-side planning (the Flint EXL3 pack placement audit) places tensors
/// with the same rule without a device.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) const ARENA_ALIGN: usize = 256;

/// The largest buffer of repacked tiles held on the host at once. Defined
/// here, above the backend trees, for the same reason as [`ARENA_ALIGN`]:
/// host-side pack planning bounds its staging with the same limit.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) const CHUNK_LIMIT: usize = 64 << 20;

/// Host time blocked in the stream-synchronise of a completed pageable copy (`write_at` /
/// `read_at`), split by direction. The same `INFERENCE_FLASH_NEXT_PROFILE` switch as the chunk
/// phase profile arms these counters. The split decides whether the routing host thread's block
/// sits in the uploads or the readbacks.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) mod page_io_block {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    static ENABLED: OnceLock<bool> = OnceLock::new();
    pub(crate) static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static READBACK_NS: AtomicU64 = AtomicU64::new(0);

    /// Arms or disarms the counters. The chunk profile's own switch passes the parsed value,
    /// so this module names no variable of any family. Returns the value set.
    pub(crate) fn arm(on: bool) -> bool {
        let _ = ENABLED.set(on);
        on
    }

    /// Whether this module records any copy. Reading this state never arms the switch. The
    /// pageable-copy path reads it before taking any clock read. Thus, while disarmed, the
    /// Qwen3.6 and Flint copies that share that path pay one load and a branch.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[inline]
    pub(crate) fn armed() -> bool {
        ENABLED.get().copied().unwrap_or(false)
    }

    /// Records `ns` spent blocked. The pageable-copy path calls this only after `armed()` said yes.
    /// The guard here keeps the counter off for any other caller. Only the native page-io wrappers
    /// call this, so it exists where they do.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[inline]
    pub(crate) fn note(upload: bool, ns: u64) {
        if ENABLED.get().copied().unwrap_or(false) {
            (if upload { &UPLOAD_NS } else { &READBACK_NS }).fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// Returns both counters and resets them. Returns `None` with nothing recorded.
    pub(crate) fn take() -> Option<(u64, u64)> {
        let up = UPLOAD_NS.swap(0, Ordering::Relaxed);
        let down = READBACK_NS.swap(0, Ordering::Relaxed);
        (up != 0 || down != 0).then_some((up, down))
    }
}

// The arena planner is pure host arithmetic: it is compiled for tests on any
// host and for the CUDA tree, which plans its device arena with it. A device
// tree that plans with it adds its own gate here.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) mod arena;

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub mod cuda;

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod mlx;

#[cfg(all(feature = "native-ane", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod ane;

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod metal;

// The Vulkan tree is gated on the feature alone. Its context runs on every host with a Vulkan
// loader, software rasterizers included, so a target gate would hide it from the tools that
// analyze this repository on Linux.
#[cfg(feature = "native-vulkan")]
pub mod vulkan;

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub use mlx::{
    BoundedIndices, GatedDeltaOutput, HostPages, MemoryStats, MlxKernels, PackedPages, PageRange,
    QuantizedKv, ResidentPackedWeight,
};

#[cfg(all(
    feature = "native-fault-qualification",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub use mlx::{QualificationFlushStats, QualificationTiming};

pub use packed::PackedWeight;
pub use rope::{RopeSpec, RopeStep};

use crate::EngError;

/// Per-adapter budget of distinct baked keys, not tapes or bytes. Settings need this checked value
/// on every backend, even without the native compile registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramLimit(usize);

impl Default for ProgramLimit {
    fn default() -> Self {
        Self(8)
    }
}

impl ProgramLimit {
    pub fn new(value: usize) -> Result<Self, EngError> {
        // Vec<u64> must be addressable even if the registry eventually fills the budget.
        if value == 0 || value > isize::MAX as usize / size_of::<u64>() {
            return Err(EngError::BadRequest(
                "compile_program_limit must be positive and fit the registry address space".into(),
            ));
        }
        Ok(Self(value))
    }

    pub fn get(self) -> usize {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationMode {
    Affine,
    Mxfp4,
    Mxfp8,
    /// E2M1 payload and E4M3 group scales. A checkpoint's outer expert multipliers
    /// are separate from this packed representation.
    Nvfp4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizationSpec {
    pub mode: QuantizationMode,
    pub bits: u32,
    pub group_size: u32,
}

impl QuantizationSpec {
    /// Metadata parsing and packed-weight construction share this one rule.
    pub(crate) fn validate(&self) -> Result<(), EngError> {
        let bits_ok = match self.mode {
            QuantizationMode::Affine => matches!(self.bits, 2..=6 | 8),
            QuantizationMode::Mxfp4 | QuantizationMode::Nvfp4 => self.bits == 4,
            QuantizationMode::Mxfp8 => self.bits == 8,
        };
        if !bits_ok {
            return Err(EngError::Checkpoint(format!(
                "bits {} are unsupported for {:?} weights",
                self.bits, self.mode
            )));
        }
        let group_ok = match self.mode {
            QuantizationMode::Affine => matches!(self.group_size, 32 | 64 | 128),
            QuantizationMode::Mxfp4 | QuantizationMode::Mxfp8 => self.group_size == 32,
            QuantizationMode::Nvfp4 => self.group_size == 16,
        };
        if !group_ok {
            return Err(EngError::Checkpoint(format!(
                "group_size {} is unsupported for {:?} weights",
                self.group_size, self.mode
            )));
        }
        Ok(())
    }
}

/// Resident unary elementwise operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Sigmoid,
    Exp,
    Sqrt,
    Rsqrt,
    Neg,
    Abs,
    Sign,
}

/// Resident binary elementwise operation with broadcasting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    LogAddExp,
}

/// Resident reduction over one axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
}

#[cfg(test)]
mod tests {
    use super::{QuantizationMode, QuantizationSpec};
    use crate::EngError;

    fn spec(mode: QuantizationMode, bits: u32, group_size: u32) -> QuantizationSpec {
        QuantizationSpec {
            mode,
            bits,
            group_size,
        }
    }

    #[test]
    fn validate_accepts_every_declared_width_and_group() {
        for bits in [2, 3, 4, 5, 6, 8] {
            for group in [32, 64, 128] {
                spec(QuantizationMode::Affine, bits, group)
                    .validate()
                    .unwrap();
            }
        }
        spec(QuantizationMode::Mxfp4, 4, 32).validate().unwrap();
        spec(QuantizationMode::Mxfp8, 8, 32).validate().unwrap();
        spec(QuantizationMode::Nvfp4, 4, 16).validate().unwrap();
    }

    #[test]
    fn validate_names_the_rejected_field() {
        use QuantizationMode::{Affine, Mxfp4, Mxfp8, Nvfp4};
        for (candidate, field) in [
            (spec(Affine, 0, 64), "bits"),
            (spec(Affine, 7, 64), "bits"),
            (spec(Affine, u32::MAX, 64), "bits"),
            (spec(Mxfp4, 8, 32), "bits"),
            (spec(Mxfp8, 4, 32), "bits"),
            (spec(Nvfp4, 8, 16), "bits"),
            (spec(Affine, 4, 0), "group_size"),
            (spec(Affine, 4, 16), "group_size"),
            (spec(Affine, 4, 256), "group_size"),
            (spec(Mxfp4, 4, 64), "group_size"),
            (spec(Mxfp8, 8, 128), "group_size"),
            (spec(Nvfp4, 4, 32), "group_size"),
        ] {
            let Err(EngError::Checkpoint(message)) = candidate.validate() else {
                panic!("{candidate:?} must fail");
            };
            assert!(message.contains(field), "{candidate:?}: {message}");
            let other = if field == "bits" {
                "group_size"
            } else {
                "bits"
            };
            assert!(!message.contains(other), "{candidate:?}: {message}");
        }
    }

    fn balanced_paren_slice(text: &str, open_paren: usize) -> &str {
        let mut depth = 0usize;
        for (offset, ch) in text[open_paren..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        return &text[open_paren + 1..open_paren + offset];
                    }
                }
                _ => {}
            }
        }
        panic!("unterminated parenthesized slice");
    }

    fn split_top_level_commas(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut start = 0usize;
        let (mut paren, mut bracket, mut brace) = (0usize, 0usize, 0usize);
        for (idx, ch) in text.char_indices() {
            match ch {
                '(' => paren += 1,
                ')' => paren = paren.saturating_sub(1),
                '[' => bracket += 1,
                ']' => bracket = bracket.saturating_sub(1),
                '{' => brace += 1,
                '}' => brace = brace.saturating_sub(1),
                ',' if paren == 0 && bracket == 0 && brace == 0 => {
                    let piece = text[start..idx]
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ");
                    if !piece.is_empty() {
                        out.push(piece);
                    }
                    start = idx + 1;
                }
                _ => {}
            }
        }
        let tail = text[start..]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !tail.is_empty() {
            out.push(tail);
        }
        out
    }

    #[test]
    fn page_touch_metal_bindings_match_context_read_pages() {
        let msl = include_str!("metal/native/page_touch.metal")
            .lines()
            .map(|line| line.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        let sig_start = msl
            .find("kernel void page_touch(")
            .expect("page_touch kernel declaration");
        let open_sig = sig_start + "kernel void page_touch".len();
        let params = split_top_level_commas(balanced_paren_slice(&msl, open_sig));
        let mut buffer_params: Vec<(usize, String)> = Vec::new();
        for param in &params {
            if let Some((_, rest)) = param.split_once("[[buffer(") {
                let idx_text = rest
                    .split(")]]")
                    .next()
                    .expect("closing ]] in buffer attribute");
                let idx: usize = idx_text.trim().parse().expect("numeric buffer index");
                buffer_params.push((idx, param.clone()));
            }
        }
        assert_eq!(
            buffer_params.len(),
            3,
            "expected 3 buffer bindings: {params:?}"
        );
        assert_eq!(buffer_params[0].0, 0);
        assert!(
            buffer_params[0].1.contains("device const uchar *bytes"),
            "buffer(0) must be read-only mapped bytes: {:?}",
            buffer_params[0]
        );
        assert_eq!(buffer_params[1].0, 1);
        assert!(
            buffer_params[1].1.contains("device uint *touched"),
            "buffer(1) must be writable touched output: {:?}",
            buffer_params[1]
        );
        assert_eq!(buffer_params[2].0, 2);
        assert!(
            buffer_params[2].1.contains("constant ulong &len"),
            "buffer(2) must be eight-byte len scalar: {:?}",
            buffer_params[2]
        );

        let ctx_src = include_str!("metal/context.rs");
        let fn_start = ctx_src
            .find("pub(crate) fn read_pages(")
            .expect("MetalContext::read_pages");
        let launch_rel = ctx_src[fn_start..]
            .find("self.launch_repeated(")
            .expect("launch_repeated in read_pages");
        let open_launch = fn_start + launch_rel + "self.launch_repeated".len();
        let launch_args = split_top_level_commas(balanced_paren_slice(ctx_src, open_launch));
        assert!(
            launch_args.len() >= 3,
            "launch_repeated args: {launch_args:?}"
        );
        let slice_arg = launch_args[1]
            .strip_prefix("&[")
            .and_then(|s| s.strip_suffix(']'))
            .expect("bindings slice in launch_repeated");
        let bindings = split_top_level_commas(slice_arg);
        assert_eq!(
            bindings.len(),
            2,
            "read_pages buffer bindings: {bindings:?}"
        );
        assert!(
            bindings[0].starts_with("buffer.range(") && bindings[0].ends_with(".binding()"),
            "binding index 0 must be mapped buffer: {:?}",
            bindings[0]
        );
        assert!(
            bindings[1].starts_with("touched.range(") && bindings[1].ends_with(".binding()"),
            "binding index 1 must be writable touched buffer: {:?}",
            bindings[1]
        );
        assert_eq!(
            launch_args[2], "&(bytes as u64).to_le_bytes()",
            "setBytes parameter bound at index count (2) must be byte length"
        );

        let bridge = include_str!("metal/bridge.mm");
        let dispatch_start = bridge
            .find("int inference_metal_command_dispatch(")
            .expect("inference_metal_command_dispatch in bridge.mm");
        let dispatch_body = &bridge[dispatch_start..];
        assert!(
            dispatch_body.contains("[encoder setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:offsets[i] atIndex:i];"),
            "bridge.mm must bind buffers at indices 0..count"
        );
        assert!(
            dispatch_body.contains("[encoder setBytes:bytes length:bytes_len atIndex:count];"),
            "bridge.mm must bind scalar bytes at index count"
        );
    }
}
