//! The embedding row gather of the resident step.
//!
//! The embedding table stays on the device and the token id is read there, so a captured step
//! needs no host-known token. A host-table variant is deferred.
//!
//! [`CudaContext::embed`] queues one kernel on a [`DeviceStream`] and returns after queueing. It
//! allocates nothing, copies nothing and never synchronizes. A fault in the queued work surfaces at
//! the next synchronize of the stream. Row `t` of the output is row `ids[t]` of the tiled token
//! embedding as f32, bit equal to `crate::weights::dequantize`. The kernel reads the ids at run
//! time. Thus a captured graph needs no host-known token and the ids range may be rewritten between
//! two launches.
//!
//! A bad device id (outside `0..n_rows`) writes a row of NaN, reads no weight and ORs status bit
//! 4 into `status`. A poisoned token word is -1, and an all-NaN argmax row also gives -1. The
//! caller passes `ResidentState::step_status()` (the status word of the `StepParams` block)
//! as `status`. The word cannot tell this cause from an invalid step state, so the host message of
//! mask 4 names both. [`check_host_ids`] refuses a host-known id before upload.
//!
//! Every refusal is a `BadRequest` and happens before any native call. The reason is that a status
//! from the native layer other than an allocation failure latches the backend terminal. In order,
//! these rules apply. The backend is usable. `ids`, `x` and `status` belong to this context. The
//! table is Q4_K or Q8_0 and a gather shape. `m` is in `1..=4096`. The tiles belong to this
//! context. `ids` holds `4 m` bytes at a 4-byte offset. `x` holds `4 m k` bytes at a 16-byte
//! offset. `status` holds 4 bytes at a 4-byte offset. `x` and `status`, which the kernel writes,
//! overlap none of the other ranges. Every number fits a C int. The stream belongs to this context.
//! A refused call changes nothing. The rules mirror `valid()` in `embed.cu`: Rust rejects
//! everything C rejects.

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{Claim, require_apart, require_fit};
use crate::kernels::cuda::native::resident::embed::{
    EmbedDenseRaw, EmbedRaw, embed_dense_launch, embed_launch,
};
use crate::kernels::cuda::native::resident::matvec_gguf::{EmbedGgufRaw, embed_gguf_launch};
use crate::kernels::cuda::native::{TileVec, Tiled, TiledType};
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::{
    CHUNK_LIMIT, CudaContext, DeviceBuffer, DeviceRange, DeviceStream, NativeWeight, QuantTensor,
    TiledWeight,
};
use crate::weights::GgufType;

pub(crate) const EMBED_MAX_TOKENS: usize = 4096;
const EMBED_MAX_ROWS: usize = 1 << 28;
const EMBED_MAX_K: usize = 32768;

pub(crate) struct EmbedCall<'b> {
    /// The tiled token embedding, Q4_K or Q8_0.
    pub(crate) weight: &'b TiledWeight,
    /// `m` device ints, read at kernel run time (4-byte offset, at least `4 m` bytes).
    pub(crate) ids: DeviceRange<'b>,
    /// `m` rows of `k` floats, written in full (16-byte offset, at least `4 m k` bytes).
    pub(crate) x: DeviceRange<'b>,
    /// The step status word (4-byte offset, at least 4 bytes). A bad id ORs bit 4 into it.
    pub(crate) status: DeviceRange<'b>,
    pub(crate) m: usize,
}

pub(crate) fn embed_x_bytes(m: usize, k: usize) -> Result<usize, EngError> {
    m.checked_mul(k)
        .and_then(|values| values.checked_mul(size_of::<f32>()))
        .ok_or_else(|| EngError::BadRequest("the CUDA embedding output size overflows".to_owned()))
}

pub(crate) fn check_shape(n_rows: usize, k: usize) -> Result<(), EngError> {
    let rows_ok = (8..=EMBED_MAX_ROWS).contains(&n_rows) && n_rows.is_multiple_of(8);
    let k_ok = (256..=EMBED_MAX_K).contains(&k) && k.is_multiple_of(256);
    if rows_ok && k_ok {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "the CUDA embedding gather needs rows as a multiple of 8 up to {EMBED_MAX_ROWS} and k as a \
         multiple of 256 up to {EMBED_MAX_K}, got {n_rows} rows of {k}"
    )))
}

/// `BadRequest` for the first host-known token id outside `0..n_rows`. A prompt id the host knows
/// is refused here, before upload. The device path is for ids the host cannot see.
pub(crate) fn check_host_ids(ids: &[i32], n_rows: usize) -> Result<(), EngError> {
    let table = i64::try_from(n_rows).unwrap_or(i64::MAX);
    match ids.iter().find(|&&id| !(0..table).contains(&i64::from(id))) {
        None => Ok(()),
        Some(id) => Err(EngError::BadRequest(format!(
            "the token id {id} is outside the embedding table of {n_rows} rows"
        ))),
    }
}

/// The table, token ids, output rows and step status word of one gather against the file's own Q4_K
/// blocks. The result is bitwise equal to [`EmbedCall`] on the same weights, for readers that hold
/// a [`NativeWeight`]. The table is a PLAIN matrix: a rank-3 stack (`experts() == Some(_)`) is
/// refused. The kernel reads the ids at run time, as in [`EmbedCall`].
pub(crate) struct EmbedNativeCall<'b> {
    /// The native token embedding, any type with a native kernel.
    pub(crate) weight: &'b NativeWeight,
    /// `m` device ints, read at kernel run time (4-byte offset, at least `4 m` bytes).
    pub(crate) ids: DeviceRange<'b>,
    /// `m` rows of `k` floats, written in full (16-byte offset, at least `4 m k` bytes).
    pub(crate) x: DeviceRange<'b>,
    /// The step status word (4-byte offset, at least 4 bytes). A bad id ORs bit 4 into it.
    pub(crate) status: DeviceRange<'b>,
    pub(crate) m: usize,
}

/// The value format of a dense embedding table.
pub(crate) use crate::kernels::cuda::native::resident::embed::DenseEmbedType as DenseEmbed;

/// One gather from a dense table. `table` holds `n_rows` rows of `k` values of `ty`, row major
/// (16-byte offset). The ids, the output rows and the status word are as in [`EmbedCall`]. Each
/// value widens to f32 exactly, so row `t` equals the host widening of row `ids[t]` bit for bit.
pub(crate) struct EmbedDenseCall<'b> {
    pub(crate) table: DeviceRange<'b>,
    pub(crate) ty: DenseEmbed,
    pub(crate) n_rows: usize,
    pub(crate) k: usize,
    pub(crate) ids: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) m: usize,
}

/// `BadRequest` for a native table that is not a gather shape. `n_rows` can be any count in
/// `1..=2^28` (no 8-row rule: the file's rows are what they are). `k` is a positive multiple of the
/// type's block size, from 32 up to 32768.
fn check_native_shape(quant: QuantType, n_rows: usize, k: usize) -> Result<(), EngError> {
    let rows_ok = (1..=EMBED_MAX_ROWS).contains(&n_rows);
    let k_ok = (32..=EMBED_MAX_K).contains(&k) && k.is_multiple_of(quant.block_size());
    if rows_ok && k_ok {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "the CUDA native embedding gather needs rows from 1 up to {EMBED_MAX_ROWS} and k as a \
         multiple of the {quant:?} block of {} up to {EMBED_MAX_K}, got {n_rows} rows of {k}",
        quant.block_size()
    )))
}

/// Bytes of the native blocks of the table: `weight_bytes` of `quant` (`n_rows` rows of
/// `k / block_size` blocks).
fn native_blocks_bytes(quant: QuantType, n_rows: usize, k: usize) -> Result<usize, EngError> {
    quant
        .weight_bytes(n_rows, k)
        .ok_or_else(|| EngError::BadRequest("the CUDA embedding table size overflows".to_owned()))
}

impl CudaContext {
    /// Queues the gather of rows `ids[0..m]` of the tiled table into `call.x` on `stream`.
    ///
    /// Returns `BadRequest` for a stream or buffer of another adapter. Also returns it for a table
    /// that is not Q4_K or Q8_0 or not a gather shape. Also returns it for `m` outside `1..=4096`
    /// or a short or misaligned `ids`, `x` or `status` range. Also returns it for
    /// an `x` or `status` that overlaps another range of the call.
    /// A bad id on the device is not an error here. It writes a NaN row and sets status bit
    /// 4, which the caller reads with `StepStatus`.
    pub(crate) fn embed(&self, stream: &DeviceStream, call: EmbedCall<'_>) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_embed(&call)?;
        self.launch_on(stream, |stream_raw| embed_launch(stream_raw, &raw))
    }

    /// Queues the native gather of `call` on `stream` for a table of any quantized type with a
    /// native kernel. For Q4_K, it is bitwise equal to [`Self::embed`] on the same weights.
    ///
    /// Returns `BadRequest` for a stream or buffer of another adapter. Also returns it for a table
    /// that is not a native gather shape, or a stack rather than a plain matrix. Also returns it
    /// for `m` outside `1..=4096` or a short or misaligned `ids`, `x` or `status` range. Also
    /// returns it for an `x` or `status` that overlaps another range of the call. A bad id on the
    /// device writes a NaN row and sets status bit 4, as in [`Self::embed`].
    pub(crate) fn embed_native(
        &self,
        stream: &DeviceStream,
        call: EmbedNativeCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_embed_native(&call)?;
        self.launch_on(stream, |stream_raw| embed_gguf_launch(stream_raw, &raw))
    }

    fn plan_embed_native<'b>(
        &self,
        call: &EmbedNativeCall<'b>,
    ) -> Result<EmbedGgufRaw<'b>, EngError> {
        let (ids_raw, x_raw, status_raw) = (
            self.raw_range(&call.ids)?,
            self.raw_range(&call.x)?,
            self.raw_range(&call.status)?,
        );
        let (k, n_rows) = (call.weight.k(), call.weight.n_rows());
        let quant = call.weight.quant();
        if let Some(experts) = call.weight.experts() {
            return Err(EngError::BadRequest(format!(
                "the CUDA native embedding gather takes a plain matrix, got a stack of \
                 {experts} experts"
            )));
        }
        check_native_shape(quant, n_rows, k)?;
        if !(1..=EMBED_MAX_TOKENS).contains(&call.m) {
            return Err(EngError::BadRequest(format!(
                "the CUDA embedding gather takes 1 to {EMBED_MAX_TOKENS} tokens, got {}",
                call.m
            )));
        }
        let blocks_bytes = native_blocks_bytes(quant, n_rows, k)?;
        let blocks = call.weight.buffer().range(0, blocks_bytes)?;
        let blocks_raw = self.raw_range(&blocks)?;
        let x_need = embed_x_bytes(call.m, k)?;
        let ids_need = call.m * size_of::<i32>();
        require_fit("ids", &call.ids, ids_need, size_of::<i32>())?;
        require_fit("x", &call.x, x_need, 16)?;
        require_fit("status", &call.status, size_of::<i32>(), size_of::<i32>())?;
        let x = Claim::of("x", &call.x, x_need);
        let status = Claim::of("status", &call.status, size_of::<i32>());
        let ids = Claim::of("ids", &call.ids, ids_need);
        let blocks_claim = Claim::of("blocks", &blocks, blocks_bytes);
        require_apart(&x, &ids)?;
        require_apart(&x, &blocks_claim)?;
        require_apart(&x, &status)?;
        require_apart(&status, &ids)?;
        require_apart(&status, &blocks_claim)?;
        Ok(EmbedGgufRaw {
            ty: quant,
            blocks: blocks_raw,
            ids: ids_raw,
            x: x_raw,
            status: status_raw,
            m: call.m,
            n_rows,
            k,
        })
    }

    /// Queues the gather of rows `ids[0..m]` of the dense table into `call.x` on `stream`.
    ///
    /// Returns `BadRequest` for a stream or buffer of another adapter. Also returns it for `n_rows`
    /// outside `1..=2^28`, `k` not a multiple of 8 from 8 up to 32768, or `m` outside `1..=4096`.
    /// Also returns it for a short or misaligned `table`, `ids`, `x` or `status` range. Also
    /// returns it for an `x` or `status` that overlaps another range of the call. A bad id on the
    /// device writes a NaN row and sets status bit 4, as in [`Self::embed`].
    pub(crate) fn embed_dense(
        &self,
        stream: &DeviceStream,
        call: EmbedDenseCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_embed_dense(&call)?;
        self.launch_on(stream, |stream_raw| embed_dense_launch(stream_raw, &raw))
    }

    fn plan_embed_dense<'b>(
        &self,
        call: &EmbedDenseCall<'b>,
    ) -> Result<EmbedDenseRaw<'b>, EngError> {
        let (table_raw, ids_raw, x_raw, status_raw) = (
            self.raw_range(&call.table)?,
            self.raw_range(&call.ids)?,
            self.raw_range(&call.x)?,
            self.raw_range(&call.status)?,
        );
        let (n_rows, k) = (call.n_rows, call.k);
        if !(1..=EMBED_MAX_ROWS).contains(&n_rows)
            || !(8..=EMBED_MAX_K).contains(&k)
            || !k.is_multiple_of(8)
        {
            return Err(EngError::BadRequest(format!(
                "the CUDA dense embedding gather needs rows from 1 up to {EMBED_MAX_ROWS} and k \
                 as a multiple of 8 up to {EMBED_MAX_K}, got {n_rows} rows of {k}"
            )));
        }
        if !(1..=EMBED_MAX_TOKENS).contains(&call.m) {
            return Err(EngError::BadRequest(format!(
                "the CUDA embedding gather takes 1 to {EMBED_MAX_TOKENS} tokens, got {}",
                call.m
            )));
        }
        let table_need = n_rows
            .checked_mul(k)
            .and_then(|values| values.checked_mul(call.ty.width()))
            .ok_or_else(|| {
                EngError::BadRequest("the CUDA embedding table size overflows".to_owned())
            })?;
        let x_need = embed_x_bytes(call.m, k)?;
        let ids_need = call.m * size_of::<i32>();
        require_fit("table", &call.table, table_need, 16)?;
        require_fit("ids", &call.ids, ids_need, size_of::<i32>())?;
        require_fit("x", &call.x, x_need, 16)?;
        require_fit("status", &call.status, size_of::<i32>(), size_of::<i32>())?;
        let table = Claim::of("table", &call.table, table_need);
        let x = Claim::of("x", &call.x, x_need);
        let status = Claim::of("status", &call.status, size_of::<i32>());
        let ids = Claim::of("ids", &call.ids, ids_need);
        require_apart(&x, &ids)?;
        require_apart(&x, &table)?;
        require_apart(&x, &status)?;
        require_apart(&status, &ids)?;
        require_apart(&status, &table)?;
        Ok(EmbedDenseRaw {
            ty: call.ty,
            table: table_raw,
            ids: ids_raw,
            x: x_raw,
            status: status_raw,
            m: c_int_of("m", call.m)?,
            n_rows: c_int_of("rows", n_rows)?,
            k: c_int_of("k", k)?,
        })
    }

    fn plan_embed<'b>(&self, call: &EmbedCall<'b>) -> Result<EmbedRaw<'b>, EngError> {
        let (ids_raw, x_raw, status_raw) = (
            self.raw_range(&call.ids)?,
            self.raw_range(&call.x)?,
            self.raw_range(&call.status)?,
        );
        let layout = call.weight.layout();
        if !matches!(layout.ty, TiledType::Q4K | TiledType::Q80) {
            return Err(EngError::BadRequest(format!(
                "the CUDA embedding gather takes Q4_K or Q8_0 tiles, got {:?}",
                layout.ty
            )));
        }
        check_shape(layout.n_rows, layout.k)?;
        if !(1..=EMBED_MAX_TOKENS).contains(&call.m) {
            return Err(EngError::BadRequest(format!(
                "the CUDA embedding gather takes 1 to {EMBED_MAX_TOKENS} tokens, got {}",
                call.m
            )));
        }
        let tile_bytes = tile_bytes(layout)?;
        let tiles = call.weight.buffer().range(0, tile_bytes)?;
        let tiles_raw = self.raw_range(&tiles)?;
        let x_need = embed_x_bytes(call.m, layout.k)?;
        let ids_need = call.m * size_of::<i32>();
        require_fit("ids", &call.ids, ids_need, size_of::<i32>())?;
        require_fit("x", &call.x, x_need, 16)?;
        require_fit("status", &call.status, size_of::<i32>(), size_of::<i32>())?;
        let x = Claim::of("x", &call.x, x_need);
        let status = Claim::of("status", &call.status, size_of::<i32>());
        let ids = Claim::of("ids", &call.ids, ids_need);
        let tiles_claim = Claim::of("tiles", &tiles, tile_bytes);
        require_apart(&x, &ids)?;
        require_apart(&x, &tiles_claim)?;
        require_apart(&x, &status)?;
        require_apart(&status, &ids)?;
        require_apart(&status, &tiles_claim)?;
        Ok(EmbedRaw {
            ty: layout.ty,
            tiles: tiles_raw,
            ids: ids_raw,
            x: x_raw,
            status: status_raw,
            m: c_int_of("m", call.m)?,
            n_rows: c_int_of("rows", layout.n_rows)?,
            k: c_int_of("k", layout.k)?,
        })
    }
}

fn tile_bytes(layout: Tiled) -> Result<usize, EngError> {
    layout
        .tile_vecs()
        .and_then(|vecs| vecs.checked_mul(size_of::<TileVec>()))
        .ok_or_else(|| EngError::BadRequest("the CUDA embedding table size overflows".to_owned()))
}

/// `value` as a C int, or `BadRequest`: a failed conversion in the native layer would be an
/// adapter failure and latch the backend.
fn c_int_of(name: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| {
        EngError::BadRequest(format!(
            "the CUDA embedding {name} {value} does not fit a C int"
        ))
    })
}

#[cfg(test)]
mod tests;

/// A token embedding on the device as a GGUF file stores it. It holds blocks of a quantized type
/// with a native kernel, or rows of F16, BF16 or F32 values. [`Self::gather`] reads either form
/// with the same contract: a bad id writes a NaN row and ORs status bit 4.
pub(crate) enum EmbedTable {
    Native(NativeWeight),
    Dense {
        table: DeviceBuffer,
        ty: DenseEmbed,
        rows: usize,
        k: usize,
    },
}

impl EmbedTable {
    fn dense(kind: GgufType) -> Option<DenseEmbed> {
        match kind {
            GgufType::Bf16 => Some(DenseEmbed::Bf16),
            GgufType::F16 => Some(DenseEmbed::F16),
            GgufType::F32 => Some(DenseEmbed::F32),
            _ => None,
        }
    }

    /// Whether a device gather reads a table of `kind` as stored.
    pub(crate) fn gathers(kind: GgufType) -> bool {
        QuantType::from_gguf(kind).is_some() || Self::dense(kind).is_some()
    }

    /// Uploads the `rows` x `k` table of `kind` from its stored `bytes`.
    pub(crate) fn upload(
        ctx: &CudaContext,
        name: &str,
        (kind, rows, k): (GgufType, usize, usize),
        bytes: &[u8],
    ) -> Result<Self, EngError> {
        if let Some(ty) = Self::dense(kind) {
            let table = ctx.upload(bytes)?;
            return Ok(Self::Dense { table, ty, rows, k });
        }
        let tensor = QuantTensor {
            name,
            ty: kind,
            n_rows: rows,
            k,
            source_len: bytes.len(),
        };
        let weight = ctx.upload_native(tensor, CHUNK_LIMIT, &mut |at, dst| {
            let chunk = bytes.get(at..at + dst.len()).ok_or_else(|| {
                EngError::BadRequest(format!("a chunk of {name} escapes the tensor"))
            })?;
            dst.copy_from_slice(chunk);
            Ok(())
        })?;
        Ok(Self::Native(weight))
    }

    /// Queues the gather of the `m` rows named by the device `ids` into `x`.
    pub(crate) fn gather(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        [ids, x, status]: [DeviceRange<'_>; 3],
        m: usize,
    ) -> Result<(), EngError> {
        match self {
            Self::Native(weight) => ctx.embed_native(
                stream,
                EmbedNativeCall {
                    weight,
                    ids,
                    x,
                    status,
                    m,
                },
            ),
            Self::Dense { table, ty, rows, k } => ctx.embed_dense(
                stream,
                EmbedDenseCall {
                    table: table.range(0, rows * k * ty.width())?,
                    ty: *ty,
                    n_rows: *rows,
                    k: *k,
                    ids,
                    x,
                    status,
                    m,
                },
            ),
        }
    }
}
