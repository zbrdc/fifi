//! Safe CUDA launch wrappers for opt-in post-RoPE / relative-attention orthogonal Walsh-Hadamard KV
//! transforms (`H_128` for Inkling 2, `H_256` for Qwen3.6 / Raon-1). The module also holds the real
//! nibble-packed symmetric `Int4G32` KV storage + split-K decode attention.
//!
//! All entries remain opt-in until full-model numerical quality, memory safety, persistence,
//! CoW compatibility, and live serving performance gates pass.

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::hadamard_kv::{
    AttnDecodeQ4Raw, HadamardRowsRaw, Kv4PackRaw, KvAsym4Fp16Raw, KvInt4CarrierRaw,
    attn_decode_q4_launch, hadamard_rows_launch, kv_asym4_fp16_launch, kv_int4_carrier_launch,
    kv4_pack_launch,
};
use crate::kernels::cuda::resident::kv8_append::{GROUP, Kv8Data, Kv8Shape};

/// Sentinel `sign_seed` that skips FWHT inside `kv4_pack_chunk` for already rotated inputs.
#[allow(
    dead_code,
    reason = "staged sentinel used by packed-Int4 qualification tests"
)]
pub(crate) const HADAMARD_SKIP_SEED: u64 = u64::MAX;

const MAX_HEADS: usize = 256;
const MAX_KV_HEADS: usize = 64;
const MAX_ROWS: usize = 65_535;
const MAX_CELLS: usize = (1 << 30) - 1;
const MAX_SPLITS: usize = 128;

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("{tag}: {detail}"))
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("{value} exceeds i32::MAX")))
}

fn check_head_dim(tag: &str, head_dim: usize) -> Result<(), EngError> {
    if head_dim != 128 && head_dim != 256 {
        return Err(rule(
            tag,
            &format!("head_dim is {head_dim}, expected 128 or 256"),
        ));
    }
    Ok(())
}

/// Pure byte size of one real nibble-packed symmetric Int4G32 payload plane
/// (`uint8 [n_kv_head][cells][head_dim / 2]`).
#[allow(dead_code, reason = "staged packed-Int4 storage sizing")]
pub(crate) fn kv4_packed_bytes(
    n_kv_head: usize,
    cells: usize,
    head_dim: usize,
) -> Result<usize, EngError> {
    check_head_dim("kv4_packed_bytes", head_dim)?;
    n_kv_head
        .checked_mul(cells)
        .and_then(|v| v.checked_mul(head_dim / 2))
        .ok_or_else(|| EngError::MemoryPlan("kv4_packed_bytes overflow".to_owned()))
}

/// Pure byte size of one symmetric Int4G32 fp16 scale plane
/// (`fp16 [n_kv_head][cells][head_dim / 32]`).
#[allow(dead_code, reason = "staged packed-Int4 storage sizing")]
pub(crate) fn kv4_scale_bytes(
    n_kv_head: usize,
    cells: usize,
    head_dim: usize,
) -> Result<usize, EngError> {
    check_head_dim("kv4_scale_bytes", head_dim)?;
    n_kv_head
        .checked_mul(cells)
        .and_then(|v| v.checked_mul(head_dim / GROUP))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| EngError::MemoryPlan("kv4_scale_bytes overflow".to_owned()))
}

/// Pure byte size of `attn_decode_q4` split-K partial scratch (`f32 [n_head][splits][2 + head_dim]`).
#[allow(dead_code, reason = "staged packed-Int4 decode scratch sizing")]
pub(crate) fn attn_q4_part_bytes(
    n_head: usize,
    splits: usize,
    head_dim: usize,
) -> Result<usize, EngError> {
    check_head_dim("attn_q4_part_bytes", head_dim)?;
    n_head
        .checked_mul(splits)
        .and_then(|v| v.checked_mul(2 + head_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::MemoryPlan("attn_q4_part_bytes overflow".to_owned()))
}

/// In-place forward (`x -> H_d (D x)`) or inverse (`x -> D (H_d x)`, optionally fused with
/// `sigmoid(gate)` from `proj`) orthogonal Walsh-Hadamard transform over `[rows][n_head][head_dim]`.
pub(crate) struct HadamardRowsCall<'b> {
    pub(crate) x: DeviceRange<'b>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    pub(crate) sign_seed: u64,
    pub(crate) rows: usize,
    pub(crate) n_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) ld: usize,
    pub(crate) inverse: bool,
}

/// In-place post-RoPE Walsh-Hadamard + asymmetric Int4G32 (`[0..15]`, fp16 scale + min) round-trip
/// directly on Fp16 KV planes (`fp16 [cells][n_kv_head][head_dim]`).
pub(crate) struct KvAsym4Fp16Call<'b> {
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) sign_seed: u64,
    pub(crate) rows: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cells: usize,
}

/// Real nibble-packed symmetric Int4G32 chunk append (`uint8 [n_kv_head][cells][head_dim / 2]`).
#[allow(dead_code, reason = "staged packed-Int4 append call")]
pub(crate) struct Kv4PackCall<'b> {
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) k_packed: DeviceRange<'b>,
    pub(crate) k_scales: DeviceRange<'b>,
    pub(crate) v_packed: DeviceRange<'b>,
    pub(crate) v_scales: DeviceRange<'b>,
    pub(crate) sign_seed: u64,
    pub(crate) pos0: usize,
    pub(crate) rows: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cells: usize,
}

/// Split-K direct 4-bit nibble decode attention call (`m = 1`, ungated).
#[allow(dead_code, reason = "staged packed-Int4 decode call")]
pub(crate) struct AttnDecodeQ4Call<'b> {
    pub(crate) q: DeviceRange<'b>,
    pub(crate) k_packed: DeviceRange<'b>,
    pub(crate) k_scales: DeviceRange<'b>,
    pub(crate) v_packed: DeviceRange<'b>,
    pub(crate) v_scales: DeviceRange<'b>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) scale: f32,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cells: usize,
    pub(crate) kv_len: usize,
    pub(crate) splits: usize,
}

fn check_kv_carrier(tag: &str, shape: &Kv8Shape, data: &Kv8Data<'_>) -> Result<(), EngError> {
    if !(1..=MAX_ROWS).contains(&shape.rows) {
        return Err(rule(
            tag,
            &format!("rows {} outside 1..={MAX_ROWS}", shape.rows),
        ));
    }
    if !(1..=MAX_KV_HEADS).contains(&shape.n_kv_head) {
        return Err(rule(
            tag,
            &format!("n_kv_head {} outside 1..={MAX_KV_HEADS}", shape.n_kv_head),
        ));
    }
    check_head_dim(tag, shape.head_dim)?;
    if shape.cells < shape.rows || shape.cells > MAX_CELLS {
        return Err(rule(
            tag,
            &format!("cells {} outside {}..={MAX_CELLS}", shape.cells, shape.rows),
        ));
    }
    if shape.ring != 0 {
        return Err(rule(tag, "linear KV planes only (ring must be 0)"));
    }
    let (rows, codes, scales) = (shape.row_bytes(), shape.code_bytes(), shape.scale_bytes());
    require_fit("k", &data.k, rows, 4)?;
    require_fit("v", &data.v, rows, 4)?;
    require_fit("k_codes", &data.k_codes, codes, 4)?;
    require_fit("k_scales", &data.k_scales, scales, 4)?;
    require_fit("v_codes", &data.v_codes, codes, 4)?;
    require_fit("v_scales", &data.v_scales, scales, 4)?;
    let written = [
        Claim::of("k_codes", &data.k_codes, codes),
        Claim::of("k_scales", &data.k_scales, scales),
        Claim::of("v_codes", &data.v_codes, codes),
        Claim::of("v_scales", &data.v_scales, scales),
    ];
    let read = [Claim::of("k", &data.k, rows), Claim::of("v", &data.v, rows)];
    for (i, w) in written.iter().enumerate() {
        for other in written[i + 1..].iter().chain(read.iter()) {
            require_apart(w, other)?;
        }
    }
    Ok(())
}

impl CudaContext {
    /// Queues in-place Walsh-Hadamard transform (`H_d (D x)` forward, `D (H_d x)` inverse,
    /// optionally fused with sigmoid gate from `proj` on inverse).
    pub(crate) fn hadamard_rows(
        &self,
        stream: &DeviceStream,
        call: HadamardRowsCall<'_>,
    ) -> Result<(), EngError> {
        const TAG: &str = "hadamard_rows";
        self.ensure_usable()?;
        if !(1..=MAX_ROWS).contains(&call.rows) {
            return Err(rule(
                TAG,
                &format!("rows {} outside 1..={MAX_ROWS}", call.rows),
            ));
        }
        if !(1..=MAX_HEADS).contains(&call.n_head) {
            return Err(rule(
                TAG,
                &format!("n_head {} outside 1..={MAX_HEADS}", call.n_head),
            ));
        }
        check_head_dim(TAG, call.head_dim)?;
        if call.proj.is_some() && !call.inverse {
            return Err(rule(TAG, "proj gate is only valid on inverse transform"));
        }
        let x_bytes = call
            .rows
            .checked_mul(call.n_head)
            .and_then(|v| v.checked_mul(call.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule(TAG, "x size overflow"))?;
        require_fit("x", &call.x, x_bytes, 4)?;
        let raw_proj = if let Some(proj) = &call.proj {
            let min_ld = call
                .n_head
                .checked_mul(2)
                .and_then(|v| v.checked_mul(call.head_dim))
                .ok_or_else(|| rule(TAG, "gate width overflow"))?;
            if call.ld < min_ld {
                return Err(rule(
                    TAG,
                    &format!("ld {} is below required gate width {min_ld}", call.ld),
                ));
            }
            let proj_bytes = (call.rows - 1)
                .checked_mul(call.ld)
                .and_then(|v| v.checked_add(min_ld))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| rule(TAG, "proj size overflow"))?;
            require_fit("proj", proj, proj_bytes, 4)?;
            require_apart(
                &Claim::of("x", &call.x, x_bytes),
                &Claim::of("proj", proj, proj_bytes),
            )?;
            Some(self.raw_range(proj)?)
        } else {
            None
        };
        let raw = HadamardRowsRaw {
            x: self.raw_range(&call.x)?,
            proj: raw_proj,
            sign_seed: call.sign_seed,
            rows: to_int(TAG, call.rows)?,
            n_head: to_int(TAG, call.n_head)?,
            head_dim: to_int(TAG, call.head_dim)?,
            ld: to_int(TAG, call.ld)?,
            inverse: call.inverse,
        };
        self.launch_on(stream, move |raw_stream| {
            hadamard_rows_launch(raw_stream, raw)
        })
    }

    /// Decode append of symmetric `Int4G32` (`[-7..7]`, optional `sink_tokens` at `Int8G32`)
    /// into existing `Int8G32` carrier planes using device `pos` and `status` words.
    pub(crate) fn kv_int4_carrier_append(
        &self,
        stream: &DeviceStream,
        shape: Kv8Shape,
        data: Kv8Data<'_>,
        pos: DeviceRange<'_>,
        status: DeviceRange<'_>,
        sink_tokens: usize,
    ) -> Result<(), EngError> {
        const TAG: &str = "kv_int4_carrier_append";
        self.ensure_usable()?;
        check_kv_carrier(TAG, &shape, &data)?;
        require_fit("pos", &pos, 4, 4)?;
        require_fit("status", &status, 4, 4)?;
        let status_claim = Claim::of("status", &status, 4);
        for other in [
            Claim::of("k", &data.k, shape.row_bytes()),
            Claim::of("v", &data.v, shape.row_bytes()),
            Claim::of("k_codes", &data.k_codes, shape.code_bytes()),
            Claim::of("k_scales", &data.k_scales, shape.scale_bytes()),
            Claim::of("v_codes", &data.v_codes, shape.code_bytes()),
            Claim::of("v_scales", &data.v_scales, shape.scale_bytes()),
            Claim::of("pos", &pos, 4),
        ] {
            require_apart(&status_claim, &other)?;
        }
        let raw = KvInt4CarrierRaw {
            k: self.raw_range(&data.k)?,
            v: self.raw_range(&data.v)?,
            k_codes: self.raw_range(&data.k_codes)?,
            k_scales: self.raw_range(&data.k_scales)?,
            v_codes: self.raw_range(&data.v_codes)?,
            v_scales: self.raw_range(&data.v_scales)?,
            pos_dev: Some(self.raw_range(&pos)?),
            status: Some(self.raw_range(&status)?),
            pos0: 0,
            rows: to_int(TAG, shape.rows)?,
            n_kv_head: to_int(TAG, shape.n_kv_head)?,
            head_dim: to_int(TAG, shape.head_dim)?,
            cells: to_int(TAG, shape.cells)?,
            sink_tokens: to_int(TAG, sink_tokens)?,
        };
        self.launch_on(stream, move |raw_stream| {
            kv_int4_carrier_launch(raw_stream, raw)
        })
    }

    /// Prefill chunk append of symmetric `Int4G32` (`[-7..7]`, optional `sink_tokens` at `Int8G32`)
    /// into existing `Int8G32` carrier planes at host `pos0`.
    pub(crate) fn kv_int4_carrier_chunk(
        &self,
        stream: &DeviceStream,
        shape: Kv8Shape,
        data: Kv8Data<'_>,
        pos0: usize,
        sink_tokens: usize,
    ) -> Result<(), EngError> {
        const TAG: &str = "kv_int4_carrier_chunk";
        self.ensure_usable()?;
        check_kv_carrier(TAG, &shape, &data)?;
        if pos0
            .checked_add(shape.rows)
            .is_none_or(|end| end > shape.cells)
        {
            return Err(rule(
                TAG,
                &format!(
                    "pos0 {pos0} + rows {} exceeds cells {}",
                    shape.rows, shape.cells
                ),
            ));
        }
        let raw = KvInt4CarrierRaw {
            k: self.raw_range(&data.k)?,
            v: self.raw_range(&data.v)?,
            k_codes: self.raw_range(&data.k_codes)?,
            k_scales: self.raw_range(&data.k_scales)?,
            v_codes: self.raw_range(&data.v_codes)?,
            v_scales: self.raw_range(&data.v_scales)?,
            pos_dev: None,
            status: None,
            pos0: to_int(TAG, pos0)?,
            rows: to_int(TAG, shape.rows)?,
            n_kv_head: to_int(TAG, shape.n_kv_head)?,
            head_dim: to_int(TAG, shape.head_dim)?,
            cells: to_int(TAG, shape.cells)?,
            sink_tokens: to_int(TAG, sink_tokens)?,
        };
        self.launch_on(stream, move |raw_stream| {
            kv_int4_carrier_launch(raw_stream, raw)
        })
    }

    fn kv_asym4_fp16_common(
        &self,
        stream: &DeviceStream,
        tag: &str,
        call: KvAsym4Fp16Call<'_>,
        pos_dev: Option<DeviceRange<'_>>,
        status: Option<DeviceRange<'_>>,
        pos0: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !(1..=MAX_ROWS).contains(&call.rows) {
            return Err(rule(
                tag,
                &format!("rows {} outside 1..={MAX_ROWS}", call.rows),
            ));
        }
        if !(1..=MAX_KV_HEADS).contains(&call.n_kv_head) {
            return Err(rule(
                tag,
                &format!("n_kv_head {} outside 1..={MAX_KV_HEADS}", call.n_kv_head),
            ));
        }
        check_head_dim(tag, call.head_dim)?;
        if call.cells < call.rows || call.cells > MAX_CELLS {
            return Err(rule(
                tag,
                &format!("cells {} outside {}..={MAX_CELLS}", call.cells, call.rows),
            ));
        }
        if pos_dev.is_none()
            && pos0
                .checked_add(call.rows)
                .is_none_or(|end| end > call.cells)
        {
            return Err(rule(
                tag,
                &format!(
                    "pos0 {pos0} + rows {} exceeds cells {}",
                    call.rows, call.cells
                ),
            ));
        }
        let cache_bytes = call
            .cells
            .checked_mul(call.n_kv_head)
            .and_then(|v| v.checked_mul(call.head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| rule(tag, "cache size overflow"))?;
        require_fit("k_cache", &call.k_cache, cache_bytes, 4)?;
        require_fit("v_cache", &call.v_cache, cache_bytes, 4)?;
        let kc = Claim::of("k_cache", &call.k_cache, cache_bytes);
        let vc = Claim::of("v_cache", &call.v_cache, cache_bytes);
        require_apart(&kc, &vc)?;
        let (raw_pos, raw_status) = match (pos_dev, status) {
            (Some(p), Some(s)) => {
                require_fit("pos", &p, 4, 4)?;
                require_fit("status", &s, 4, 4)?;
                let pc = Claim::of("pos", &p, 4);
                let sc = Claim::of("status", &s, 4);
                require_apart(&kc, &pc)?;
                require_apart(&vc, &pc)?;
                require_apart(&sc, &kc)?;
                require_apart(&sc, &vc)?;
                require_apart(&sc, &pc)?;
                (Some(self.raw_range(&p)?), Some(self.raw_range(&s)?))
            }
            (None, None) => (None, None),
            _ => return Err(rule(tag, "pos and status must both be Some or both None")),
        };
        let raw = KvAsym4Fp16Raw {
            k_cache: self.raw_range(&call.k_cache)?,
            v_cache: self.raw_range(&call.v_cache)?,
            pos_dev: raw_pos,
            status: raw_status,
            sign_seed: call.sign_seed,
            pos0: to_int(tag, pos0)?,
            rows: to_int(tag, call.rows)?,
            n_kv_head: to_int(tag, call.n_kv_head)?,
            head_dim: to_int(tag, call.head_dim)?,
            cells: to_int(tag, call.cells)?,
        };
        self.launch_on(stream, move |raw_stream| {
            kv_asym4_fp16_launch(raw_stream, raw)
        })
    }

    /// Decode in-place Hadamard + asymmetric Int4G32 round-trip on Fp16 KV caches.
    pub(crate) fn kv_asym4_fp16_append(
        &self,
        stream: &DeviceStream,
        call: KvAsym4Fp16Call<'_>,
        pos: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.kv_asym4_fp16_common(
            stream,
            "kv_asym4_fp16_append",
            call,
            Some(pos),
            Some(status),
            0,
        )
    }

    /// Prefill chunk in-place Hadamard + asymmetric Int4G32 round-trip on Fp16 KV caches.
    pub(crate) fn kv_asym4_fp16_chunk(
        &self,
        stream: &DeviceStream,
        call: KvAsym4Fp16Call<'_>,
        pos0: usize,
    ) -> Result<(), EngError> {
        self.kv_asym4_fp16_common(stream, "kv_asym4_fp16_chunk", call, None, None, pos0)
    }

    /// Packs `rows` f32 K/V tokens into real nibble-packed symmetric `Int4G32` planes
    /// (`uint8 [n_kv_head][cells][head_dim / 2]` + `fp16` scales).
    #[allow(
        dead_code,
        reason = "staged packed-Int4 kernel exercised by CUDA tests"
    )]
    pub(crate) fn kv4_pack_chunk(
        &self,
        stream: &DeviceStream,
        call: Kv4PackCall<'_>,
    ) -> Result<(), EngError> {
        const TAG: &str = "kv4_pack_chunk";
        self.ensure_usable()?;
        if !(1..=MAX_ROWS).contains(&call.rows) {
            return Err(rule(
                TAG,
                &format!("rows {} outside 1..={MAX_ROWS}", call.rows),
            ));
        }
        if !(1..=MAX_KV_HEADS).contains(&call.n_kv_head) {
            return Err(rule(
                TAG,
                &format!("n_kv_head {} outside 1..={MAX_KV_HEADS}", call.n_kv_head),
            ));
        }
        check_head_dim(TAG, call.head_dim)?;
        if call.cells < call.rows || call.cells > MAX_CELLS {
            return Err(rule(
                TAG,
                &format!("cells {} outside {}..={MAX_CELLS}", call.cells, call.rows),
            ));
        }
        if call
            .pos0
            .checked_add(call.rows)
            .is_none_or(|end| end > call.cells)
        {
            return Err(rule(
                TAG,
                &format!(
                    "pos0 {} + rows {} exceeds cells {}",
                    call.pos0, call.rows, call.cells
                ),
            ));
        }
        let in_bytes = call
            .rows
            .checked_mul(call.n_kv_head)
            .and_then(|v| v.checked_mul(call.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule(TAG, "input size overflow"))?;
        let pack_bytes = kv4_packed_bytes(call.n_kv_head, call.cells, call.head_dim)?;
        let scale_bytes = kv4_scale_bytes(call.n_kv_head, call.cells, call.head_dim)?;
        require_fit("k", &call.k, in_bytes, 4)?;
        require_fit("v", &call.v, in_bytes, 4)?;
        require_fit("k_packed", &call.k_packed, pack_bytes, 4)?;
        require_fit("k_scales", &call.k_scales, scale_bytes, 4)?;
        require_fit("v_packed", &call.v_packed, pack_bytes, 4)?;
        require_fit("v_scales", &call.v_scales, scale_bytes, 4)?;
        let written = [
            Claim::of("k_packed", &call.k_packed, pack_bytes),
            Claim::of("k_scales", &call.k_scales, scale_bytes),
            Claim::of("v_packed", &call.v_packed, pack_bytes),
            Claim::of("v_scales", &call.v_scales, scale_bytes),
        ];
        let read = [
            Claim::of("k", &call.k, in_bytes),
            Claim::of("v", &call.v, in_bytes),
        ];
        for (i, w) in written.iter().enumerate() {
            for other in written[i + 1..].iter().chain(read.iter()) {
                require_apart(w, other)?;
            }
        }
        let raw = Kv4PackRaw {
            k: self.raw_range(&call.k)?,
            v: self.raw_range(&call.v)?,
            k_packed: self.raw_range(&call.k_packed)?,
            k_scales: self.raw_range(&call.k_scales)?,
            v_packed: self.raw_range(&call.v_packed)?,
            v_scales: self.raw_range(&call.v_scales)?,
            sign_seed: call.sign_seed,
            pos0: to_int(TAG, call.pos0)?,
            rows: to_int(TAG, call.rows)?,
            n_kv_head: to_int(TAG, call.n_kv_head)?,
            head_dim: to_int(TAG, call.head_dim)?,
            cells: to_int(TAG, call.cells)?,
        };
        self.launch_on(stream, move |raw_stream| kv4_pack_launch(raw_stream, raw))
    }

    /// Direct split-K decode attention reading real nibble-packed symmetric `Int4G32` KV planes.
    #[allow(
        dead_code,
        reason = "staged packed-Int4 kernel exercised by CUDA tests"
    )]
    pub(crate) fn attn_decode_q4(
        &self,
        stream: &DeviceStream,
        call: AttnDecodeQ4Call<'_>,
    ) -> Result<(), EngError> {
        const TAG: &str = "attn_decode_q4";
        self.ensure_usable()?;
        if !call.scale.is_finite() || call.scale <= 0.0 {
            return Err(rule(TAG, "scale must be finite and positive"));
        }
        if !(1..=MAX_HEADS).contains(&call.n_head)
            || !(1..=MAX_KV_HEADS).contains(&call.n_kv_head)
            || !call.n_head.is_multiple_of(call.n_kv_head)
        {
            return Err(rule(
                TAG,
                &format!(
                    "invalid heads n_head={} n_kv_head={}",
                    call.n_head, call.n_kv_head
                ),
            ));
        }
        check_head_dim(TAG, call.head_dim)?;
        if call.cells < 1 || call.cells > MAX_CELLS || call.kv_len < 1 || call.kv_len > call.cells {
            return Err(rule(
                TAG,
                &format!("kv_len {} outside 1..=cells {}", call.kv_len, call.cells),
            ));
        }
        if !(1..=MAX_SPLITS).contains(&call.splits) {
            return Err(rule(
                TAG,
                &format!("splits {} outside 1..={MAX_SPLITS}", call.splits),
            ));
        }
        let q_bytes = call
            .n_head
            .checked_mul(call.head_dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule(TAG, "q size overflow"))?;
        let pack_bytes = kv4_packed_bytes(call.n_kv_head, call.cells, call.head_dim)?;
        let scale_bytes = kv4_scale_bytes(call.n_kv_head, call.cells, call.head_dim)?;
        let part_bytes = attn_q4_part_bytes(call.n_head, call.splits, call.head_dim)?;
        require_fit("q", &call.q, q_bytes, 4)?;
        require_fit("k_packed", &call.k_packed, pack_bytes, 4)?;
        require_fit("k_scales", &call.k_scales, scale_bytes, 4)?;
        require_fit("v_packed", &call.v_packed, pack_bytes, 4)?;
        require_fit("v_scales", &call.v_scales, scale_bytes, 4)?;
        require_fit("part", &call.part, part_bytes, 4)?;
        require_fit("out", &call.out, q_bytes, 4)?;
        let written = [
            Claim::of("part", &call.part, part_bytes),
            Claim::of("out", &call.out, q_bytes),
        ];
        let read = [
            Claim::of("q", &call.q, q_bytes),
            Claim::of("k_packed", &call.k_packed, pack_bytes),
            Claim::of("k_scales", &call.k_scales, scale_bytes),
            Claim::of("v_packed", &call.v_packed, pack_bytes),
            Claim::of("v_scales", &call.v_scales, scale_bytes),
        ];
        require_apart(&written[0], &written[1])?;
        for w in &written {
            for r in &read {
                require_apart(w, r)?;
            }
        }
        let raw = AttnDecodeQ4Raw {
            q: self.raw_range(&call.q)?,
            k_packed: self.raw_range(&call.k_packed)?,
            k_scales: self.raw_range(&call.k_scales)?,
            v_packed: self.raw_range(&call.v_packed)?,
            v_scales: self.raw_range(&call.v_scales)?,
            part: self.raw_range(&call.part)?,
            out: self.raw_range(&call.out)?,
            scale: call.scale,
            n_head: to_int(TAG, call.n_head)?,
            n_kv_head: to_int(TAG, call.n_kv_head)?,
            head_dim: to_int(TAG, call.head_dim)?,
            cells: to_int(TAG, call.cells)?,
            kv_len: to_int(TAG, call.kv_len)?,
            splits: to_int(TAG, call.splits)?,
        };
        self.launch_on(stream, move |raw_stream| {
            attn_decode_q4_launch(raw_stream, raw)
        })
    }
}

#[cfg(test)]
mod tests;
