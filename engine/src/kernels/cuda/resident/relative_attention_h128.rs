//! Safe CUDA launch wrappers for the shared `H_128` Walsh-Hadamard + symmetric `Int4G32` /
//! `Int8G32` relative-attention execution path (Inkling 2, `head_dim = 128`).
//!
//! Remains opt-in until full-model numerical quality, RTX 4050 residency/throughput,
//! persistence, and retrieval qualification gates pass.
#![allow(
    dead_code,
    reason = "staged opt-in Inkling H_128 relative-attention wrapper under qualification"
)]

use std::ffi::c_int;

use crate::EngError;
use crate::family::kv_format::{
    KvBasis, KvFormat, KvSignPolicy, KvSinkPolicy, KvStoredRepr, KvTransformMeta,
};
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::relative_attention_h128::{
    RelativeH128Raw, relative_h128_decode_launch, relative_h128_tile_launch,
};

pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const INT8_HEAD_BYTES: usize = 128 + 8; // 136 B/head
pub(crate) const INT4_SYM_HEAD_BYTES: usize = 64 + 8; // 72 B/head (-47.1%)
pub(crate) const MAX_SPLITS: usize = 128;
pub(crate) const SPLIT_FLOATS_PER_HEAD_SPLIT: usize = 2 + HEAD_DIM;
pub(crate) const SKIP_SEED: u64 = u64::MAX;

const MAX_HEADS: usize = 64;
const MAX_KV_HEADS: usize = 32;
const MAX_GQA: usize = 8;
const MAX_REL_DIMS: usize = 32;
const MAX_ROWS: usize = 4096;
const MAX_CELLS: usize = (1 << 30) - 1;
const MAX_SINK_TOKENS: usize = 64;

/// Ring storage format for `H_128` relative attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum RelativeH128Format {
    /// `136 B/head` split plane: `int8[cap][kv_heads][128]` + `fp16[cap][kv_heads][4]`.
    Int8 = 0,
    /// `72 B/head` split plane (`-47.1%` vs Int8): `uint8[cap][kv_heads][64]` + `fp16[cap][kv_heads][4]`.
    Int4Sym = 1,
}

impl RelativeH128Format {
    pub(crate) const fn head_bytes(self) -> usize {
        match self {
            Self::Int8 => INT8_HEAD_BYTES,
            Self::Int4Sym => INT4_SYM_HEAD_BYTES,
        }
    }

    pub(crate) fn ring_bytes(self, capacity: usize, kv_heads: usize) -> Result<usize, EngError> {
        capacity
            .checked_mul(kv_heads)
            .and_then(|v| v.checked_mul(self.head_bytes()))
            .ok_or_else(|| EngError::MemoryPlan("relative_h128: ring size overflow".to_owned()))
    }

    pub(crate) const fn kv_format(self) -> KvFormat {
        match self {
            Self::Int8 => KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            Self::Int4Sym => KvFormat::Int4 {
                group: 32,
                scale_bytes: 2,
            },
        }
    }

    /// Builds the corresponding Honeycomb snapshot compatibility descriptor.
    pub(crate) const fn transform_meta(
        self,
        sign_salt: Option<u64>,
        sink_tokens: u16,
    ) -> KvTransformMeta {
        let sign = match sign_salt {
            Some(salt) => KvSignPolicy::SplitMix64LayerV1 { salt },
            None => KvSignPolicy::None,
        };
        let sink = if sink_tokens > 0 {
            KvSinkPolicy::PreserveF16 {
                tokens: sink_tokens,
            }
        } else {
            KvSinkPolicy::None
        };
        KvTransformMeta {
            basis: KvBasis::SylvesterFwht128,
            sign,
            sink,
            repr: KvStoredRepr::Native,
        }
    }
}

/// Pure byte size of one `F16` sink sidecar plane (`fp16[sink_tokens][kv_heads][128]`).
pub(crate) fn sink_plane_bytes(sink_tokens: usize, kv_heads: usize) -> Result<usize, EngError> {
    sink_tokens
        .checked_mul(kv_heads)
        .and_then(|v| v.checked_mul(HEAD_DIM))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| EngError::MemoryPlan("relative_h128: sink sidecar overflow".to_owned()))
}

/// Pure byte size of the split-K scratch buffer (`f32[query_heads][splits][130]`).
pub(crate) fn split_scratch_bytes(query_heads: usize, splits: usize) -> Result<usize, EngError> {
    query_heads
        .checked_mul(splits)
        .and_then(|v| v.checked_mul(SPLIT_FLOATS_PER_HEAD_SPLIT))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::MemoryPlan("relative_h128: split scratch overflow".to_owned()))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RelativeH128Shape {
    pub(crate) query_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) relative_dims: usize,
    pub(crate) relative_extent: usize,
    pub(crate) capacity: usize,
    pub(crate) kv_format: RelativeH128Format,
    pub(crate) sink_tokens: usize,
    pub(crate) sign_seed: u64,
}

pub(crate) struct RelativeH128Io<'b> {
    pub(crate) out: DeviceRange<'b>,
    pub(crate) keys: DeviceRange<'b>,
    pub(crate) values: DeviceRange<'b>,
    pub(crate) sink_keys: Option<DeviceRange<'b>>,
    pub(crate) sink_values: Option<DeviceRange<'b>>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) relative: DeviceRange<'b>,
    pub(crate) table: DeviceRange<'b>,
    pub(crate) sinks: DeviceRange<'b>,
    pub(crate) gates: DeviceRange<'b>,
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("{tag}: {detail}"))
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("{value} exceeds i32::MAX")))
}

enum LaunchMode<'a> {
    Decode {
        pos: DeviceRange<'a>,
        split_scratch: DeviceRange<'a>,
        splits: usize,
    },
    Tile {
        first_pos: usize,
        rows: usize,
    },
}

fn validate_and_pack<'a>(
    ctx: &CudaContext,
    tag: &str,
    shape: &RelativeH128Shape,
    io: &RelativeH128Io<'a>,
    mode: LaunchMode<'a>,
) -> Result<RelativeH128Raw<'a>, EngError> {
    let (rows, first_pos, pos_dev, split_scratch, splits) = match mode {
        LaunchMode::Decode {
            pos,
            split_scratch,
            splits,
        } => (1usize, 0usize, Some(pos), Some(split_scratch), splits),
        LaunchMode::Tile { first_pos, rows } => (rows, first_pos, None, None, 1usize),
    };
    if !(1..=MAX_ROWS).contains(&rows) {
        return Err(rule(tag, &format!("rows {rows} outside 1..={MAX_ROWS}")));
    }
    if !(1..=MAX_KV_HEADS).contains(&shape.kv_heads)
        || !(shape.kv_heads..=MAX_HEADS).contains(&shape.query_heads)
        || !shape.query_heads.is_multiple_of(shape.kv_heads)
    {
        return Err(rule(
            tag,
            &format!(
                "invalid heads query={} kv={}",
                shape.query_heads, shape.kv_heads
            ),
        ));
    }
    let group = shape.query_heads / shape.kv_heads;
    if !(1..=MAX_GQA).contains(&group) {
        return Err(rule(tag, &format!("gqa group {group} exceeds {MAX_GQA}")));
    }
    if !(1..=MAX_REL_DIMS).contains(&shape.relative_dims) || shape.relative_extent == 0 {
        return Err(rule(tag, "invalid relative bias shape"));
    }
    if shape.capacity == 0 || shape.capacity > MAX_CELLS {
        return Err(rule(tag, "invalid ring capacity"));
    }
    if shape.sink_tokens > MAX_SINK_TOKENS {
        return Err(rule(
            tag,
            &format!(
                "sink_tokens {} exceeds {MAX_SINK_TOKENS}",
                shape.sink_tokens
            ),
        ));
    }

    let q_bytes = rows
        .checked_mul(shape.query_heads)
        .and_then(|v| v.checked_mul(HEAD_DIM * 4))
        .ok_or_else(|| rule(tag, "q size overflow"))?;
    let kv_in_bytes = rows
        .checked_mul(shape.kv_heads)
        .and_then(|v| v.checked_mul(HEAD_DIM * 4))
        .ok_or_else(|| rule(tag, "kv input size overflow"))?;
    let rel_bytes = rows
        .checked_mul(shape.query_heads)
        .and_then(|v| v.checked_mul(shape.relative_dims * 4))
        .ok_or_else(|| rule(tag, "relative size overflow"))?;
    let table_bytes = shape
        .relative_dims
        .checked_mul(shape.relative_extent)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule(tag, "table size overflow"))?;
    let sinks_bytes = rows
        .checked_mul(shape.query_heads * 4)
        .ok_or_else(|| rule(tag, "sinks size overflow"))?;
    let ring_bytes = shape.kv_format.ring_bytes(shape.capacity, shape.kv_heads)?;

    require_fit("out", &io.out, q_bytes, 4)?;
    require_fit("keys", &io.keys, ring_bytes, 4)?;
    require_fit("values", &io.values, ring_bytes, 4)?;
    require_fit("status", &io.status, 4, 4)?;
    require_fit("q", &io.q, q_bytes, 4)?;
    require_fit("k", &io.k, kv_in_bytes, 4)?;
    require_fit("v", &io.v, kv_in_bytes, 4)?;
    require_fit("relative", &io.relative, rel_bytes, 4)?;
    require_fit("table", &io.table, table_bytes, 4)?;
    require_fit("sinks", &io.sinks, sinks_bytes, 4)?;
    require_fit("gates", &io.gates, q_bytes, 4)?;

    let mut written = vec![
        Claim::of("out", &io.out, q_bytes),
        Claim::of("keys", &io.keys, ring_bytes),
        Claim::of("values", &io.values, ring_bytes),
        Claim::of("status", &io.status, 4),
    ];
    let mut read = vec![
        Claim::of("q", &io.q, q_bytes),
        Claim::of("k", &io.k, kv_in_bytes),
        Claim::of("v", &io.v, kv_in_bytes),
        Claim::of("relative", &io.relative, rel_bytes),
        Claim::of("table", &io.table, table_bytes),
        Claim::of("sinks", &io.sinks, sinks_bytes),
        Claim::of("gates", &io.gates, q_bytes),
    ];

    let (raw_sk, raw_sv) = if shape.sink_tokens > 0 {
        let sk = io
            .sink_keys
            .as_ref()
            .ok_or_else(|| rule(tag, "sink_keys required when sink_tokens > 0"))?;
        let sv = io
            .sink_values
            .as_ref()
            .ok_or_else(|| rule(tag, "sink_values required when sink_tokens > 0"))?;
        let sb = sink_plane_bytes(shape.sink_tokens, shape.kv_heads)?;
        require_fit("sink_keys", sk, sb, 8)?;
        require_fit("sink_values", sv, sb, 8)?;
        written.push(Claim::of("sink_keys", sk, sb));
        written.push(Claim::of("sink_values", sv, sb));
        (Some(ctx.raw_range(sk)?), Some(ctx.raw_range(sv)?))
    } else {
        (None, None)
    };

    let raw_pos = if let Some(p) = &pos_dev {
        require_fit("pos", p, 4, 4)?;
        read.push(Claim::of("pos", p, 4));
        Some(ctx.raw_range(p)?)
    } else {
        None
    };

    let raw_scratch = if let Some(sc) = &split_scratch {
        if !(1..=MAX_SPLITS).contains(&splits) {
            return Err(rule(
                tag,
                &format!("splits {splits} outside 1..={MAX_SPLITS}"),
            ));
        }
        let sb = split_scratch_bytes(shape.query_heads, splits)?;
        require_fit("split_scratch", sc, sb, 4)?;
        written.push(Claim::of("split_scratch", sc, sb));
        Some(ctx.raw_range(sc)?)
    } else {
        None
    };

    for (i, w) in written.iter().enumerate() {
        for other in written[i + 1..].iter().chain(read.iter()) {
            require_apart(w, other)?;
        }
    }

    Ok(RelativeH128Raw {
        out: ctx.raw_range(&io.out)?,
        keys: ctx.raw_range(&io.keys)?,
        values: ctx.raw_range(&io.values)?,
        sink_keys: raw_sk,
        sink_values: raw_sv,
        split_scratch: raw_scratch,
        status: ctx.raw_range(&io.status)?,
        q: ctx.raw_range(&io.q)?,
        k: ctx.raw_range(&io.k)?,
        v: ctx.raw_range(&io.v)?,
        relative: ctx.raw_range(&io.relative)?,
        table: ctx.raw_range(&io.table)?,
        sinks: ctx.raw_range(&io.sinks)?,
        gates: ctx.raw_range(&io.gates)?,
        pos_dev: raw_pos,
        sign_seed: shape.sign_seed,
        query_heads: to_int(tag, shape.query_heads)?,
        kv_heads: to_int(tag, shape.kv_heads)?,
        relative_dims: to_int(tag, shape.relative_dims)?,
        relative_extent: to_int(tag, shape.relative_extent)?,
        capacity: to_int(tag, shape.capacity)?,
        kv_format: shape.kv_format as c_int,
        sink_tokens: to_int(tag, shape.sink_tokens)?,
        splits: to_int(tag, splits)?,
        first_pos: to_int(tag, first_pos)?,
        rows: to_int(tag, rows)?,
    })
}

impl CudaContext {
    /// Queues one split-K decode step of `H_128` relative attention (Inkling 2 global visits):
    /// rotates & appends K/V (with optional F16 sink sidecar), rotates Q in shared memory,
    /// scans the packed ring across `splits`, and fuses inverse `D_l * H_128` + sigmoid gate.
    pub(crate) fn relative_h128_decode(
        &self,
        stream: &DeviceStream,
        shape: RelativeH128Shape,
        io: RelativeH128Io<'_>,
        pos: DeviceRange<'_>,
        split_scratch: DeviceRange<'_>,
        splits: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = validate_and_pack(
            self,
            "relative_h128_decode",
            &shape,
            &io,
            LaunchMode::Decode {
                pos,
                split_scratch,
                splits,
            },
        )?;
        self.launch_on(stream, move |raw_stream| {
            relative_h128_decode_launch(raw_stream, &raw)
        })
    }

    /// Queues a causal prefill tile (`rows` tokens at `first_pos..first_pos+rows`) of `H_128`
    /// relative attention, writing rotated K/V into the ring and optional F16 sink sidecar.
    pub(crate) fn relative_h128_tile(
        &self,
        stream: &DeviceStream,
        shape: RelativeH128Shape,
        io: RelativeH128Io<'_>,
        first_pos: usize,
        rows: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if first_pos
            .checked_add(rows)
            .is_none_or(|end| end > MAX_CELLS)
        {
            return Err(rule(
                "relative_h128_tile",
                "first_pos + rows exceeds MAX_CELLS",
            ));
        }
        let raw = validate_and_pack(
            self,
            "relative_h128_tile",
            &shape,
            &io,
            LaunchMode::Tile { first_pos, rows },
        )?;
        self.launch_on(stream, move |raw_stream| {
            relative_h128_tile_launch(raw_stream, &raw)
        })
    }
}

#[cfg(test)]
mod tests;
