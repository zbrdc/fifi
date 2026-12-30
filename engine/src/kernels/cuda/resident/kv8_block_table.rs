//! Safe launch wrappers for Honeycomb block-table KV8 kernels:
//! - [`CudaContext::kv8_bt_chunk`]: prefill chunk append into a shared physical block pool.
//! - [`CudaContext::kv8_bt_append_multi`]: batched multi-row decode append across sequences.
//! - [`CudaContext::kv8_bt_decode_multi`]: batched multi-row split-KV decode attention (G=4/8 with
//!   D=128/256, G=16 with D=128, and G=4 with D=512).
//! - [`CudaContext::kv8_bt_copy_block`]: single-launch D2D block copy for CoW partial-tail forks.
//!
//! All multi-row entries read `StepParams` (`pos`/`kv_len`/`status`) and `block_table` entries on
//! the device, so a single captured CUDA Graph stays valid across decode steps and in-place
//! `block_table` updates without recapture.

#![cfg_attr(
    not(test),
    expect(dead_code, reason = "staged for Honeycomb GPU CoW KV integration")
)]

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceBuffer, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::kv8_block_table::{
    BLOCK_TOKENS, BT_ROW_BYTES, Kv8BtAppendMultiRaw, Kv8BtChunkRaw, Kv8BtCopyBlockRaw,
    Kv8BtDecodeMultiRaw, Kv8BtPrefillRaw, Kv8BtRowRaw, LAYOUT_BLOCK_MAJOR, LAYOUT_HEAD_MAJOR,
    MAX_ROWS, STEP_BYTES, kv8_bt_append_multi_launch, kv8_bt_cascade_decode_multi_launch,
    kv8_bt_cascade_suffix_combine_launch, kv8_bt_chunk_launch, kv8_bt_copy_block_launch,
    kv8_bt_decode_multi_launch, kv8_bt_prefill_launch, max_blocks_for, valid_block_tokens,
};
use crate::kernels::cuda::resident::attn_decode::AttnSplit;
use crate::kernels::cuda::resident::attn_decode_q8::attn_q8_part_bytes_for;
use crate::kernels::cuda::resident::kv8_append::{
    GROUP as QUANT_GROUP, Kv8CodeScale, MAX_CHUNK_ROWS, MAX_HEAD_DIM, MAX_N_KV_HEAD, MIN_HEAD_DIM,
};

/// Default tokens per physical KV8 block (`128`, matching `SessionParkStore::BLOCK_TOKENS`).
pub(crate) const KV8_BT_BLOCK_TOKENS: usize = BLOCK_TOKENS;
/// Maximum physical blocks per slab at default `block_tokens = 128` (`total_blocks * 128 < 2^30`).
pub(crate) const KV8_BT_MAX_BLOCKS: usize = (1 << 23) - 1;
/// Bytes of one device row descriptor (`inference_cuda_kv8_bt_row`).
pub(crate) const KV8_BT_ROW_BYTES: usize = BT_ROW_BYTES;

/// Checks that `block_tokens` is a supported `kv8_block_table` block width.
pub(crate) const fn kv8_bt_valid_block_tokens(block_tokens: usize) -> bool {
    valid_block_tokens(block_tokens)
}

/// Returns the maximum physical block count keeping `total_blocks * block_tokens < 2^30`.
pub(crate) const fn kv8_bt_max_blocks_for(block_tokens: usize) -> usize {
    max_blocks_for(block_tokens)
}

/// Single source of truth for `(n_head, n_kv_head, head_dim)` geometries compiled into
/// `kv8_block_table.cu` (mirrors C `valid_gqa_head_dim`).
pub(crate) const fn kv8_bt_supports_attn_geom(
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> bool {
    if n_kv_head == 0 || n_kv_head > MAX_N_KV_HEAD {
        return false;
    }
    (head_dim == 128
        && (n_head == 4 * n_kv_head || n_head == 8 * n_kv_head || n_head == 16 * n_kv_head))
        || (head_dim == 256 && (n_head == 4 * n_kv_head || n_head == 8 * n_kv_head))
        || (head_dim == 512 && n_head == 4 * n_kv_head)
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("kv8_block_table: {tag}: {detail}"))
}

/// Physical memory axis order of a shared KV8 layer slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kv8BtSlabLayout {
    /// Head-major `[n_kv_head][stride_blocks * block_tokens][elem]` (conventional or VMM fixed-VA stride).
    HeadMajor,
    /// Block-major `[total_blocks][n_kv_head][block_tokens][elem]` (single contiguous VA tail for VMM).
    BlockMajor,
}

impl Kv8BtSlabLayout {
    pub(crate) const fn raw_mode(self) -> u32 {
        match self {
            Self::HeadMajor => LAYOUT_HEAD_MAJOR,
            Self::BlockMajor => LAYOUT_BLOCK_MAJOR,
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::HeadMajor => "head_major",
            Self::BlockMajor => "block_major",
        }
    }
}

/// Geometry of a shared physical KV8 layer slab.
///
/// Explicitly separates currently mapped block bounds (`total_blocks`, enforced on device so
/// `pb == 0 || pb >= total_blocks` is refused/poisoned) from virtual head strides
/// (`code_stride_blocks`, `scale_stride_blocks`) and axis order (`layout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Kv8BtSlabShape {
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    /// Mapped physical blocks including permanently reserved `NULL_BLOCK = 0` (`>= 2`).
    pub(crate) total_blocks: usize,
    /// Physical axis order (`HeadMajor` or `BlockMajor`).
    pub(crate) layout: Kv8BtSlabLayout,
    /// Virtual head stride in blocks for `k_codes`/`v_codes` (`>= total_blocks` for `HeadMajor`,
    /// `== total_blocks` for `BlockMajor`).
    pub(crate) code_stride_blocks: usize,
    /// Virtual head stride in blocks for `k_scales`/`v_scales` (`>= total_blocks` for `HeadMajor`,
    /// `== total_blocks` for `BlockMajor`).
    pub(crate) scale_stride_blocks: usize,
    /// Logical tokens per physical block (`16`, `32`, `64`, `128`, or `256`).
    pub(crate) block_tokens: usize,
}

impl Kv8BtSlabShape {
    /// Conventional dense head-major slab where `code_stride_blocks == scale_stride_blocks == total_blocks`.
    pub(crate) const fn conventional(
        n_kv_head: usize,
        head_dim: usize,
        total_blocks: usize,
    ) -> Self {
        Self {
            n_kv_head,
            head_dim,
            total_blocks,
            layout: Kv8BtSlabLayout::HeadMajor,
            code_stride_blocks: total_blocks,
            scale_stride_blocks: total_blocks,
            block_tokens: KV8_BT_BLOCK_TOKENS,
        }
    }

    /// Head-major fixed-VA strided slab for elastic VMM backing.
    pub(crate) const fn head_major_strided(
        n_kv_head: usize,
        head_dim: usize,
        total_blocks: usize,
        code_stride_blocks: usize,
        scale_stride_blocks: usize,
    ) -> Self {
        Self {
            n_kv_head,
            head_dim,
            total_blocks,
            layout: Kv8BtSlabLayout::HeadMajor,
            code_stride_blocks,
            scale_stride_blocks,
            block_tokens: KV8_BT_BLOCK_TOKENS,
        }
    }

    /// Block-major `[pb][kvh][block_tokens][elem]` slab for elastic VMM backing with a single contiguous tail.
    pub(crate) const fn block_major(
        n_kv_head: usize,
        head_dim: usize,
        total_blocks: usize,
    ) -> Self {
        Self {
            n_kv_head,
            head_dim,
            total_blocks,
            layout: Kv8BtSlabLayout::BlockMajor,
            code_stride_blocks: total_blocks,
            scale_stride_blocks: total_blocks,
            block_tokens: KV8_BT_BLOCK_TOKENS,
        }
    }

    /// Returns a copy of this slab shape using `block_tokens` tokens per physical block.
    pub(crate) const fn with_block_tokens(mut self, block_tokens: usize) -> Self {
        self.block_tokens = block_tokens;
        self
    }

    pub(crate) fn cells(&self) -> usize {
        self.total_blocks.saturating_mul(self.block_tokens)
    }

    /// Dense payload bytes of one mapped code plane (`k_codes` or `v_codes`), excluding VA holes.
    pub(crate) fn code_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.cells())
            .saturating_mul(self.head_dim)
    }

    /// Dense payload bytes of one mapped scale plane (`k_scales` or `v_scales`), excluding VA holes.
    pub(crate) fn scale_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.cells())
            .saturating_mul(self.head_dim / QUANT_GROUP)
            .saturating_mul(2)
    }

    /// Virtual byte span covering the highest accessed address in a code plane.
    pub(crate) fn code_span_bytes(&self) -> usize {
        match self.layout {
            Kv8BtSlabLayout::HeadMajor => self
                .n_kv_head
                .saturating_sub(1)
                .saturating_mul(self.code_stride_blocks)
                .saturating_add(self.total_blocks)
                .saturating_mul(self.block_tokens)
                .saturating_mul(self.head_dim),
            Kv8BtSlabLayout::BlockMajor => self.code_bytes(),
        }
    }

    /// Virtual byte span covering the highest accessed address in a scale plane.
    pub(crate) fn scale_span_bytes(&self) -> usize {
        match self.layout {
            Kv8BtSlabLayout::HeadMajor => self
                .n_kv_head
                .saturating_sub(1)
                .saturating_mul(self.scale_stride_blocks)
                .saturating_add(self.total_blocks)
                .saturating_mul(self.block_tokens)
                .saturating_mul(self.head_dim / QUANT_GROUP)
                .saturating_mul(2),
            Kv8BtSlabLayout::BlockMajor => self.scale_bytes(),
        }
    }

    /// Byte offset of physical block `phys_block`, head `kv_head`, token `0` inside a code or scale
    /// plane.
    pub(crate) fn plane_block_byte_offset(
        &self,
        is_scale: bool,
        kv_head: usize,
        phys_block: usize,
    ) -> usize {
        let unit = if is_scale {
            (self.head_dim / QUANT_GROUP) * 2
        } else {
            self.head_dim
        };
        let cell = match self.layout {
            Kv8BtSlabLayout::HeadMajor => {
                let stride = if is_scale {
                    self.scale_stride_blocks
                } else {
                    self.code_stride_blocks
                };
                kv_head
                    .saturating_mul(stride)
                    .saturating_add(phys_block)
                    .saturating_mul(self.block_tokens)
            }
            Kv8BtSlabLayout::BlockMajor => phys_block
                .saturating_mul(self.n_kv_head)
                .saturating_add(kv_head)
                .saturating_mul(self.block_tokens),
        };
        cell.saturating_mul(unit)
    }

    pub(crate) fn total_slab_bytes(&self) -> usize {
        self.code_bytes()
            .saturating_mul(2)
            .saturating_add(self.scale_bytes().saturating_mul(2))
    }

    fn validate(&self, tag: &str) -> Result<(), EngError> {
        if !kv8_bt_valid_block_tokens(self.block_tokens) {
            return Err(rule(tag, "block_tokens must be in {16, 32, 64, 128, 256}"));
        }
        let max_blocks = kv8_bt_max_blocks_for(self.block_tokens);
        if !(1..=MAX_N_KV_HEAD).contains(&self.n_kv_head) {
            return Err(rule(tag, "n_kv_head outside 1..=64"));
        }
        if !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&self.head_dim)
            || !self.head_dim.is_multiple_of(QUANT_GROUP)
        {
            return Err(rule(tag, "head_dim must be a multiple of 32 in 32..=1024"));
        }
        if !(2..=max_blocks).contains(&self.total_blocks) {
            return Err(rule(
                tag,
                "total_blocks outside 2..=kv8_bt_max_blocks_for(block_tokens)",
            ));
        }
        match self.layout {
            Kv8BtSlabLayout::HeadMajor => {
                if self.code_stride_blocks < self.total_blocks
                    || self.code_stride_blocks > max_blocks
                    || self.scale_stride_blocks < self.total_blocks
                    || self.scale_stride_blocks > max_blocks
                {
                    return Err(rule(
                        tag,
                        "HeadMajor stride_blocks must be in total_blocks..=kv8_bt_max_blocks_for(block_tokens)",
                    ));
                }
            }
            Kv8BtSlabLayout::BlockMajor => {
                if self.code_stride_blocks != self.total_blocks
                    || self.scale_stride_blocks != self.total_blocks
                {
                    return Err(rule(
                        tag,
                        "BlockMajor stride_blocks must equal total_blocks",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// The four shared physical KV8 planes of one layer.
#[derive(Clone, Copy)]
pub(crate) struct Kv8BtSlab<'b> {
    pub(crate) shape: Kv8BtSlabShape,
    pub(crate) k_codes: DeviceRange<'b>,
    pub(crate) k_scales: DeviceRange<'b>,
    pub(crate) v_codes: DeviceRange<'b>,
    pub(crate) v_scales: DeviceRange<'b>,
}

impl<'b> Kv8BtSlab<'b> {
    fn check_fit(&self) -> Result<(), EngError> {
        let codes = self.shape.code_span_bytes();
        let scales = self.shape.scale_span_bytes();
        require_fit("k_codes", &self.k_codes, codes, 4)?;
        require_fit("k_scales", &self.k_scales, scales, 4)?;
        require_fit("v_codes", &self.v_codes, codes, 4)?;
        require_fit("v_scales", &self.v_scales, scales, 4)
    }

    fn claims(&self) -> [Claim<'b>; 4] {
        let codes = self.shape.code_span_bytes();
        let scales = self.shape.scale_span_bytes();
        [
            Claim::of("k_codes", &self.k_codes, codes),
            Claim::of("k_scales", &self.k_scales, scales),
            Claim::of("v_codes", &self.v_codes, codes),
            Claim::of("v_scales", &self.v_scales, scales),
        ]
    }

    fn check_planes_apart(&self) -> Result<(), EngError> {
        let claims = self.claims();
        for (i, a) in claims.iter().enumerate() {
            for b in &claims[i + 1..] {
                require_apart(a, b)?;
            }
        }
        Ok(())
    }
}

/// One sequence's device block table and `StepParams` block for a batched launch.
#[derive(Clone, Copy)]
pub(crate) struct Kv8BtRow<'b> {
    /// Device `u32[max_blocks]` buffer, 4-byte aligned.
    pub(crate) block_table: DeviceRange<'b>,
    /// 32-byte `StepParams` block (`pos` @ 4, `kv_len` @ 8, `status` @ 16).
    pub(crate) step: DeviceRange<'b>,
    pub(crate) max_blocks: usize,
}

enum BtRowTable<'b> {
    Owned(DeviceBuffer),
    Placed(DeviceRange<'b>),
}

/// Device-resident table of `n` [`Kv8BtRow`] descriptors.
pub(crate) struct Kv8BtRows<'b> {
    table: BtRowTable<'b>,
    rows: Vec<Kv8BtRow<'b>>,
}

impl Kv8BtRows<'_> {
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    fn range(&self) -> Result<DeviceRange<'_>, EngError> {
        match &self.table {
            BtRowTable::Owned(buf) => buf.range(0, self.rows.len() * BT_ROW_BYTES),
            BtRowTable::Placed(range) => Ok(*range),
        }
    }

    fn check_max_blocks(&self, tag: &str, max_blocks: usize) -> Result<(), EngError> {
        for row in &self.rows {
            if row.max_blocks == 0 || row.max_blocks > max_blocks {
                return Err(rule(
                    tag,
                    "row max_blocks exceeds kv8_bt_max_blocks_for(block_tokens)",
                ));
            }
        }
        Ok(())
    }

    fn check_apart_from(&self, claims: &[Claim<'_>]) -> Result<(), EngError> {
        for row in &self.rows {
            let step = Claim::of("step", &row.step, STEP_BYTES);
            let bt = Claim::of("block_table", &row.block_table, row.max_blocks * 4);
            for other in claims {
                require_apart(&step, other)?;
                require_apart(&bt, other)?;
            }
        }
        Ok(())
    }
}

pub(crate) struct Kv8BtChunkCall<'b> {
    pub(crate) slab: Kv8BtSlab<'b>,
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) block_table: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) pos0: usize,
    pub(crate) rows: usize,
    pub(crate) max_blocks: usize,
    pub(crate) code_scale: Kv8CodeScale,
}

pub(crate) struct Kv8BtAppendMultiCall<'b> {
    pub(crate) slab: Kv8BtSlab<'b>,
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) rows: &'b Kv8BtRows<'b>,
    pub(crate) code_scale: Kv8CodeScale,
}

pub(crate) struct Kv8BtDecodeMultiCall<'b> {
    pub(crate) slab: Kv8BtSlab<'b>,
    pub(crate) n_head: usize,
    pub(crate) ld: usize,
    pub(crate) split: AttnSplit,
    pub(crate) window: usize,
    pub(crate) scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    pub(crate) rows: &'b Kv8BtRows<'b>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

pub(crate) struct Kv8BtCopyBlockCall<'b> {
    pub(crate) slab: Kv8BtSlab<'b>,
    pub(crate) src_block: u32,
    pub(crate) dst_block: u32,
    pub(crate) valid_tokens: usize,
}

pub(crate) struct Kv8BtPrefillCall<'b> {
    pub(crate) slab: Kv8BtSlab<'b>,
    pub(crate) n_head: usize,
    pub(crate) ld: usize,
    pub(crate) pos0: usize,
    pub(crate) rows: usize,
    pub(crate) max_blocks: usize,
    pub(crate) window: usize,
    pub(crate) scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    pub(crate) block_table: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

impl CudaContext {
    fn encode_bt_rows(&self, rows: &[Kv8BtRow<'_>]) -> Result<Vec<u8>, EngError> {
        if !(1..=MAX_ROWS).contains(&rows.len()) {
            return Err(rule("rows", "expected 1 to 256 rows"));
        }
        let mut bytes = Vec::with_capacity(rows.len() * BT_ROW_BYTES);
        let mut step_claims = Vec::with_capacity(rows.len());
        for row in rows {
            if row.max_blocks == 0 || row.max_blocks > kv8_bt_max_blocks_for(16) {
                return Err(rule(
                    "max_blocks",
                    "max_blocks must be in 1..=kv8_bt_max_blocks_for(16)",
                ));
            }
            require_fit("block_table", &row.block_table, row.max_blocks * 4, 4)?;
            require_fit("step", &row.step, STEP_BYTES, 4)?;
            let step_claim = Claim::of("step", &row.step, STEP_BYTES);
            let bt_claim = Claim::of("block_table", &row.block_table, row.max_blocks * 4);
            require_apart(&step_claim, &bt_claim)?;
            for prev in &step_claims {
                require_apart(&step_claim, prev)?;
            }
            step_claims.push(step_claim);
            let raw = Kv8BtRowRaw {
                block_table: self.raw_range(&row.block_table)?.address().addr() as u64,
                step: self.raw_range(&row.step)?.address().addr() as u64,
                max_blocks: i32::try_from(row.max_blocks)
                    .map_err(|_| rule("max_blocks", "max_blocks overflows i32"))?,
                reserved: 0,
            };
            bytes.extend_from_slice(&raw.block_table.to_le_bytes());
            bytes.extend_from_slice(&raw.step.to_le_bytes());
            bytes.extend_from_slice(&raw.max_blocks.to_le_bytes());
            bytes.extend_from_slice(&raw.reserved.to_le_bytes());
        }
        Ok(bytes)
    }

    /// Allocates and uploads a device table of [`Kv8BtRow`] descriptors.
    pub(crate) fn kv8_bt_rows<'b>(&self, rows: &[Kv8BtRow<'b>]) -> Result<Kv8BtRows<'b>, EngError> {
        self.ensure_usable()?;
        let bytes = self.encode_bt_rows(rows)?;
        Ok(Kv8BtRows {
            table: BtRowTable::Owned(self.upload(&bytes)?),
            rows: rows.to_vec(),
        })
    }

    /// Writes [`Kv8BtRow`] descriptors into a pre-allocated buffer via stream-ordered H2D copy
    /// (zero allocations, zero host sync, CUDA Graph friendly).
    pub(crate) fn kv8_bt_rows_in<'b>(
        &self,
        stream: &DeviceStream,
        table: &'b DeviceBuffer,
        rows: &[Kv8BtRow<'b>],
    ) -> Result<Kv8BtRows<'b>, EngError> {
        self.ensure_usable()?;
        let bytes = self.encode_bt_rows(rows)?;
        if table.bytes() < bytes.len() {
            return Err(rule("rows", "target table buffer is too small"));
        }
        table.write_at_enqueue(stream, 0, &bytes)?;
        Ok(Kv8BtRows {
            table: BtRowTable::Placed(table.range(0, bytes.len())?),
            rows: rows.to_vec(),
        })
    }

    /// Borrows a pre-populated device descriptor table without enqueueing an H2D copy.
    /// That table was uploaded once at allocation of the sequence's fixed-address
    /// `block_table` and `StepParams` buffers. Thus CUDA Graph capture sees zero
    /// host-to-device descriptor traffic.
    pub(crate) fn kv8_bt_rows_prepopulated<'b>(
        &self,
        table: DeviceRange<'b>,
        rows: &[Kv8BtRow<'b>],
    ) -> Result<Kv8BtRows<'b>, EngError> {
        self.ensure_usable()?;
        let _ = self.encode_bt_rows(rows)?;
        require_fit("rows", &table, rows.len() * BT_ROW_BYTES, 8)?;
        Ok(Kv8BtRows {
            table: BtRowTable::Placed(table),
            rows: rows.to_vec(),
        })
    }

    /// Queues a prefill chunk KV8 append into a shared physical block pool via `block_table`.
    pub(crate) fn kv8_bt_chunk(
        &self,
        stream: &DeviceStream,
        call: Kv8BtChunkCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        call.slab.shape.validate("chunk")?;
        if !(1..=MAX_CHUNK_ROWS).contains(&call.rows) {
            return Err(rule("chunk", "rows must be in 1..=65535"));
        }
        if call.max_blocks == 0
            || call.max_blocks > kv8_bt_max_blocks_for(call.slab.shape.block_tokens)
        {
            return Err(rule("chunk", "max_blocks out of range"));
        }
        call.slab.check_fit()?;
        call.slab.check_planes_apart()?;
        let row_bytes = call
            .rows
            .checked_mul(call.slab.shape.n_kv_head)
            .and_then(|v| v.checked_mul(call.slab.shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("chunk", "row byte size overflow"))?;
        require_fit("k", &call.k, row_bytes, 4)?;
        require_fit("v", &call.v, row_bytes, 4)?;
        require_fit("block_table", &call.block_table, call.max_blocks * 4, 4)?;
        require_fit("status", &call.status, 4, 4)?;
        let slab_claims = call.slab.claims();
        let status_claim = Claim::of("status", &call.status, 4);
        let read_claims = [
            Claim::of("k", &call.k, row_bytes),
            Claim::of("v", &call.v, row_bytes),
            Claim::of("block_table", &call.block_table, call.max_blocks * 4),
        ];
        for w in slab_claims.iter().chain(std::iter::once(&status_claim)) {
            for r in &read_claims {
                require_apart(w, r)?;
            }
        }
        for s in &slab_claims {
            require_apart(&status_claim, s)?;
        }
        let raw = Kv8BtChunkRaw {
            k: self.raw_range(&call.k)?,
            v: self.raw_range(&call.v)?,
            k_codes: self.raw_range(&call.slab.k_codes)?,
            k_scales: self.raw_range(&call.slab.k_scales)?,
            v_codes: self.raw_range(&call.slab.v_codes)?,
            v_scales: self.raw_range(&call.slab.v_scales)?,
            block_table: self.raw_range(&call.block_table)?,
            status: self.raw_range(&call.status)?,
            pos0: call.pos0,
            t: call.rows,
            n_kv_head: call.slab.shape.n_kv_head,
            head_dim: call.slab.shape.head_dim,
            total_blocks: call.slab.shape.total_blocks,
            max_blocks: call.max_blocks,
            code_scale: call.code_scale as u32,
            layout_mode: call.slab.shape.layout.raw_mode(),
            code_stride_blocks: call.slab.shape.code_stride_blocks,
            scale_stride_blocks: call.slab.shape.scale_stride_blocks,
            block_tokens: call.slab.shape.block_tokens,
        };
        self.launch_on(stream, move |raw_stream| {
            kv8_bt_chunk_launch(raw_stream, raw)
        })
    }

    /// Queues a batched multi-row KV8 decode append into a shared physical block pool.
    pub(crate) fn kv8_bt_append_multi(
        &self,
        stream: &DeviceStream,
        call: Kv8BtAppendMultiCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        call.slab.shape.validate("append_multi")?;
        call.rows.check_max_blocks(
            "append_multi",
            kv8_bt_max_blocks_for(call.slab.shape.block_tokens),
        )?;
        call.slab.check_fit()?;
        call.slab.check_planes_apart()?;
        let n = call.rows.len();
        let row_bytes = n
            .checked_mul(call.slab.shape.n_kv_head)
            .and_then(|v| v.checked_mul(call.slab.shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("append_multi", "row byte size overflow"))?;
        require_fit("k", &call.k, row_bytes, 4)?;
        require_fit("v", &call.v, row_bytes, 4)?;
        let table = call.rows.range()?;
        let slab_claims = call.slab.claims();
        let read_claims = [
            Claim::of("k", &call.k, row_bytes),
            Claim::of("v", &call.v, row_bytes),
            Claim::of("rows", &table, n * BT_ROW_BYTES),
        ];
        for w in &slab_claims {
            for r in &read_claims {
                require_apart(w, r)?;
            }
        }
        call.rows.check_apart_from(&slab_claims)?;
        let raw = Kv8BtAppendMultiRaw {
            k: self.raw_range(&call.k)?,
            v: self.raw_range(&call.v)?,
            k_codes: self.raw_range(&call.slab.k_codes)?,
            k_scales: self.raw_range(&call.slab.k_scales)?,
            v_codes: self.raw_range(&call.slab.v_codes)?,
            v_scales: self.raw_range(&call.slab.v_scales)?,
            rows: self.raw_range(&table)?,
            n,
            n_kv_head: call.slab.shape.n_kv_head,
            head_dim: call.slab.shape.head_dim,
            total_blocks: call.slab.shape.total_blocks,
            code_scale: call.code_scale as u32,
            layout_mode: call.slab.shape.layout.raw_mode(),
            code_stride_blocks: call.slab.shape.code_stride_blocks,
            scale_stride_blocks: call.slab.shape.scale_stride_blocks,
            block_tokens: call.slab.shape.block_tokens,
        };
        self.launch_on(stream, move |raw_stream| {
            kv8_bt_append_multi_launch(raw_stream, raw)
        })
    }

    /// Checks the shared geometry, split-plan, scale and optional projection-row contract of
    /// batched decode attention before either ordinary or cascade launch preparation.
    fn validate_decode_multi_plan(
        call: &Kv8BtDecodeMultiCall<'_>,
        operation: &str,
        min_splits: usize,
        split_detail: &str,
    ) -> Result<(), EngError> {
        let shape = call.slab.shape;
        if !kv8_bt_supports_attn_geom(call.n_head, shape.n_kv_head, shape.head_dim) {
            return Err(rule(
                operation,
                "requires (G=16, D=128), (G=8, D in {128, 256}), or (G=4, D in {128, 256, 512})",
            ));
        }
        if !(min_splits..=128).contains(&call.split.max_splits)
            || call.split.min_keys < 64
            || !call.split.min_keys.is_multiple_of(64)
            || call.split.min_keys > (1 << 20)
            || !(call.scale.is_finite() && call.scale > 0.0 && call.scale < 1e30)
        {
            return Err(rule(operation, split_detail));
        }
        if call.proj.is_some() && call.ld < call.n_head * 2 * shape.head_dim {
            return Err(rule(operation, "ld below n_head * 2 * head_dim"));
        }
        Ok(())
    }

    /// Bounds-checks every decode-attention operand and builds the shared raw launch descriptor.
    fn prepare_decode_multi_raw<'b>(
        &self,
        call: &Kv8BtDecodeMultiCall<'b>,
        window: usize,
    ) -> Result<Kv8BtDecodeMultiRaw<'b>, EngError> {
        let shape = call.slab.shape;
        call.rows
            .check_max_blocks("decode_multi", kv8_bt_max_blocks_for(shape.block_tokens))?;
        let n = call.rows.len();
        let q_bytes = n * call.n_head * shape.head_dim * 4;
        let part_bytes =
            attn_q8_part_bytes_for(n, call.n_head, shape.head_dim, call.split.max_splits)?;
        require_fit("q", &call.q, q_bytes, 16)?;
        require_fit("part", &call.part, part_bytes, 16)?;
        require_fit("out", &call.out, q_bytes, 4)?;
        let proj_bytes = if let Some(proj) = &call.proj {
            let need = ((n - 1) * call.ld + call.n_head * 2 * shape.head_dim) * 4;
            require_fit("proj", proj, need, 4)?;
            need
        } else {
            0
        };
        let table = call.rows.range()?;
        let out_claim = Claim::of("out", &call.out, q_bytes);
        let part_claim = Claim::of("part", &call.part, part_bytes);
        require_apart(&out_claim, &part_claim)?;
        let mut reads = vec![
            Claim::of("q", &call.q, q_bytes),
            Claim::of("rows", &table, n * BT_ROW_BYTES),
        ];
        reads.extend(call.slab.claims());
        if let Some(proj) = &call.proj {
            reads.push(Claim::of("proj", proj, proj_bytes));
        }
        for r in &reads {
            require_apart(&out_claim, r)?;
            require_apart(&part_claim, r)?;
        }
        call.rows.check_apart_from(&[out_claim, part_claim])?;
        Ok(Kv8BtDecodeMultiRaw {
            q: self.raw_range(&call.q)?,
            proj: call.proj.as_ref().map(|p| self.raw_range(p)).transpose()?,
            k_codes: self.raw_range(&call.slab.k_codes)?,
            k_scales: self.raw_range(&call.slab.k_scales)?,
            v_codes: self.raw_range(&call.slab.v_codes)?,
            v_scales: self.raw_range(&call.slab.v_scales)?,
            rows: self.raw_range(&table)?,
            part: self.raw_range(&call.part)?,
            out: self.raw_range(&call.out)?,
            n,
            ld: if call.proj.is_some() { call.ld } else { 0 },
            n_head: call.n_head,
            n_kv_head: shape.n_kv_head,
            head_dim: shape.head_dim,
            total_blocks: shape.total_blocks,
            max_splits: call.split.max_splits,
            min_keys: call.split.min_keys,
            window,
            scale: call.scale,
            layout_mode: shape.layout.raw_mode(),
            code_stride_blocks: shape.code_stride_blocks,
            scale_stride_blocks: shape.scale_stride_blocks,
            block_tokens: shape.block_tokens,
        })
    }

    /// Queues batched multi-row split-KV decode attention over a shared physical block pool.
    pub(crate) fn kv8_bt_decode_multi(
        &self,
        stream: &DeviceStream,
        call: Kv8BtDecodeMultiCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        call.slab.shape.validate("decode_multi")?;
        call.slab.check_fit()?;
        Self::validate_decode_multi_plan(&call, "decode_multi", 1, "invalid split plan or scale")?;
        let raw = self.prepare_decode_multi_raw(&call, call.window)?;
        self.launch_on(stream, move |raw_stream| {
            kv8_bt_decode_multi_launch(raw_stream, raw)
        })
    }

    /// Queues two-stage shared-prefix cascade decode attention over a shared physical block pool.
    /// Caller proves that all `call.rows.len() >= 2` sequences share physical blocks
    /// `0..(shared_prefix_tokens / block_tokens)` and each has `kv_len > shared_prefix_tokens`.
    pub(crate) fn kv8_bt_cascade_decode_multi(
        &self,
        stream: &DeviceStream,
        call: Kv8BtDecodeMultiCall<'_>,
        shared_prefix_tokens: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        call.slab.shape.validate("cascade_decode_multi")?;
        call.slab.check_fit()?;
        let shape = call.slab.shape;
        require_fit("k_codes", &call.slab.k_codes, shape.code_span_bytes(), 16)?;
        require_fit("v_codes", &call.slab.v_codes, shape.code_span_bytes(), 16)?;
        require_fit("k_scales", &call.slab.k_scales, shape.scale_span_bytes(), 8)?;
        require_fit("v_scales", &call.slab.v_scales, shape.scale_span_bytes(), 8)?;
        let n = call.rows.len();
        let bt = shape.block_tokens;
        if n < 2
            || call.window != 0
            || shared_prefix_tokens < bt
            || !shared_prefix_tokens.is_multiple_of(bt)
            || (shared_prefix_tokens / bt) >= shape.total_blocks
        {
            return Err(rule(
                "cascade_decode_multi",
                "requires n>=2, window=0, and valid shared_prefix_tokens multiple of block_tokens",
            ));
        }
        Self::validate_decode_multi_plan(
            &call,
            "cascade_decode_multi",
            2,
            "invalid split plan (max_splits>=2) or scale",
        )?;
        let raw = self.prepare_decode_multi_raw(&call, 0)?;
        self.launch_on(stream, move |raw_stream| {
            kv8_bt_cascade_decode_multi_launch(raw_stream, raw, shared_prefix_tokens)
        })
    }

    /// Runs the private-suffix decode stage over `[shared_prefix_tokens, kv_len)` and merges
    /// FA2-layout shared-prefix partials from `prefix_part` into `call.out`.
    pub(crate) fn kv8_bt_cascade_suffix_combine(
        &self,
        stream: &DeviceStream,
        call: Kv8BtDecodeMultiCall<'_>,
        shared_prefix_tokens: usize,
        prefix_part: DeviceRange<'_>,
        n_prefix_splits: usize,
        prefix_min_keys: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        call.slab.shape.validate("cascade_suffix_combine")?;
        call.slab.check_fit()?;
        let shape = call.slab.shape;
        require_fit("k_codes", &call.slab.k_codes, shape.code_span_bytes(), 16)?;
        require_fit("v_codes", &call.slab.v_codes, shape.code_span_bytes(), 16)?;
        require_fit("k_scales", &call.slab.k_scales, shape.scale_span_bytes(), 8)?;
        require_fit("v_scales", &call.slab.v_scales, shape.scale_span_bytes(), 8)?;
        let n = call.rows.len();
        let bt = shape.block_tokens;
        if n < 2
            || call.window != 0
            || n_prefix_splits == 0
            || n_prefix_splits >= call.split.max_splits
            || prefix_min_keys < 32
            || !prefix_min_keys.is_multiple_of(32)
            || prefix_min_keys > (1 << 20)
            || shared_prefix_tokens < bt
            || !shared_prefix_tokens.is_multiple_of(bt)
            || (shared_prefix_tokens / bt) >= shape.total_blocks
        {
            return Err(rule(
                "cascade_suffix_combine",
                "requires n>=2, window=0, 1<=n_prefix_splits<max_splits, prefix_min_keys multiple of 32, and valid shared_prefix_tokens multiple of block_tokens",
            ));
        }
        Self::validate_decode_multi_plan(
            &call,
            "cascade_suffix_combine",
            2,
            "invalid split plan (max_splits>=2) or scale",
        )?;
        let g = call.n_head / shape.n_kv_head;
        let q_tiles = n.div_ceil(8);
        let pre_bytes = q_tiles
            .checked_mul(8)
            .and_then(|v| v.checked_mul(shape.n_kv_head))
            .and_then(|v| v.checked_mul(n_prefix_splits))
            .and_then(|v| v.checked_mul(g))
            .and_then(|v| v.checked_mul(2 + shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("cascade_suffix_combine", "prefix_part byte size overflows"))?;
        require_fit("prefix_part", &prefix_part, pre_bytes, 16)?;
        let pre_claim = Claim::of("prefix_part", &prefix_part, pre_bytes);
        let part_bytes =
            attn_q8_part_bytes_for(n, call.n_head, shape.head_dim, call.split.max_splits)?;
        let out_bytes = n
            .checked_mul(call.n_head)
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("cascade_suffix_combine", "out byte size overflows"))?;
        require_apart(&pre_claim, &Claim::of("part", &call.part, part_bytes))?;
        require_apart(&pre_claim, &Claim::of("out", &call.out, out_bytes))?;
        let raw = self.prepare_decode_multi_raw(&call, 0)?;
        let raw_pre = self.raw_range(&prefix_part)?;
        self.launch_on(stream, move |raw_stream| {
            kv8_bt_cascade_suffix_combine_launch(
                raw_stream,
                raw,
                shared_prefix_tokens,
                raw_pre,
                n_prefix_splits,
                prefix_min_keys,
            )
        })
    }

    /// Queues a single-launch D2D block copy (`src_block -> dst_block`, `valid_tokens` in `1..=block_tokens`)
    /// across all KV heads and all four KV8 planes for CoW partial-tail sequence forks.
    pub(crate) fn kv8_bt_copy_block(
        &self,
        stream: &DeviceStream,
        call: Kv8BtCopyBlockCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        call.slab.shape.validate("copy_block")?;
        if call.slab.shape.total_blocks < 3 {
            return Err(rule("copy_block", "total_blocks must be >= 3"));
        }
        let tb = call.slab.shape.total_blocks as u32;
        if call.src_block == 0
            || call.src_block >= tb
            || call.dst_block == 0
            || call.dst_block >= tb
            || call.src_block == call.dst_block
        {
            return Err(rule(
                "copy_block",
                "invalid or aliasing src_block/dst_block",
            ));
        }
        if !(1..=call.slab.shape.block_tokens).contains(&call.valid_tokens) {
            return Err(rule(
                "copy_block",
                "valid_tokens must be in 1..=block_tokens",
            ));
        }
        call.slab.check_fit()?;
        call.slab.check_planes_apart()?;
        let raw = Kv8BtCopyBlockRaw {
            k_codes: self.raw_range(&call.slab.k_codes)?,
            k_scales: self.raw_range(&call.slab.k_scales)?,
            v_codes: self.raw_range(&call.slab.v_codes)?,
            v_scales: self.raw_range(&call.slab.v_scales)?,
            n_kv_head: call.slab.shape.n_kv_head,
            head_dim: call.slab.shape.head_dim,
            total_blocks: call.slab.shape.total_blocks,
            src_block: call.src_block,
            dst_block: call.dst_block,
            valid_tokens: call.valid_tokens,
            layout_mode: call.slab.shape.layout.raw_mode(),
            code_stride_blocks: call.slab.shape.code_stride_blocks,
            scale_stride_blocks: call.slab.shape.scale_stride_blocks,
            block_tokens: call.slab.shape.block_tokens,
        };
        self.launch_on(stream, move |raw_stream| {
            kv8_bt_copy_block_launch(raw_stream, raw)
        })
    }

    /// Queues causal multi-row prefill attention over a shared physical block pool via
    /// `block_table` (`G=4/8, D=128/256`, `G=16, D=128`, and `G=4, D=512`, zero partial scratch).
    pub(crate) fn kv8_bt_prefill(
        &self,
        stream: &DeviceStream,
        call: Kv8BtPrefillCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        call.slab.shape.validate("prefill")?;
        call.slab.check_fit()?;
        let shape = call.slab.shape;
        require_fit("k_codes", &call.slab.k_codes, shape.code_span_bytes(), 16)?;
        require_fit("v_codes", &call.slab.v_codes, shape.code_span_bytes(), 16)?;
        require_fit("k_scales", &call.slab.k_scales, shape.scale_span_bytes(), 8)?;
        require_fit("v_scales", &call.slab.v_scales, shape.scale_span_bytes(), 8)?;
        if !(1..=MAX_CHUNK_ROWS).contains(&call.rows) {
            return Err(rule("prefill", "rows must be in 1..=65535"));
        }
        if call.max_blocks == 0 || call.max_blocks > kv8_bt_max_blocks_for(shape.block_tokens) {
            return Err(rule("prefill", "max_blocks out of range"));
        }
        if !kv8_bt_supports_attn_geom(call.n_head, shape.n_kv_head, shape.head_dim) {
            return Err(rule(
                "prefill",
                "requires (G=16, D=128), (G=8, D in {128, 256}), or (G=4, D in {128, 256, 512})",
            ));
        }
        if !(call.scale.is_finite() && call.scale > 0.0 && call.scale < 1e30) {
            return Err(rule("prefill", "invalid scale"));
        }
        let q_bytes = call
            .rows
            .checked_mul(call.n_head)
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("prefill", "q byte size overflow"))?;
        require_fit("q", &call.q, q_bytes, 16)?;
        require_fit("out", &call.out, q_bytes, 4)?;
        require_fit("block_table", &call.block_table, call.max_blocks * 4, 4)?;
        let out_claim = Claim::of("out", &call.out, q_bytes);
        let mut reads = vec![
            Claim::of("q", &call.q, q_bytes),
            Claim::of("block_table", &call.block_table, call.max_blocks * 4),
        ];
        if let Some(proj) = &call.proj {
            let min_ld = call
                .n_head
                .checked_mul(2)
                .and_then(|v| v.checked_mul(shape.head_dim))
                .ok_or_else(|| rule("prefill", "ld overflow"))?;
            if call.ld < min_ld {
                return Err(rule("prefill", "ld < 2 * n_head * head_dim"));
            }
            let proj_bytes = call
                .rows
                .checked_mul(call.ld)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| rule("prefill", "proj byte size overflow"))?;
            require_fit("proj", proj, proj_bytes, 4)?;
            reads.push(Claim::of("proj", proj, proj_bytes));
        }
        reads.extend(call.slab.claims());
        for r in &reads {
            require_apart(&out_claim, r)?;
        }
        let raw = Kv8BtPrefillRaw {
            q: self.raw_range(&call.q)?,
            proj: call.proj.as_ref().map(|p| self.raw_range(p)).transpose()?,
            k_codes: self.raw_range(&call.slab.k_codes)?,
            k_scales: self.raw_range(&call.slab.k_scales)?,
            v_codes: self.raw_range(&call.slab.v_codes)?,
            v_scales: self.raw_range(&call.slab.v_scales)?,
            block_table: self.raw_range(&call.block_table)?,
            out: self.raw_range(&call.out)?,
            pos0: call.pos0,
            m: call.rows,
            ld: call.ld,
            n_head: call.n_head,
            n_kv_head: shape.n_kv_head,
            head_dim: shape.head_dim,
            total_blocks: shape.total_blocks,
            max_blocks: call.max_blocks,
            window: call.window,
            scale: call.scale,
            layout_mode: shape.layout.raw_mode(),
            code_stride_blocks: shape.code_stride_blocks,
            scale_stride_blocks: shape.scale_stride_blocks,
            block_tokens: shape.block_tokens,
        };
        self.launch_on(stream, move |raw_stream| {
            kv8_bt_prefill_launch(raw_stream, raw)
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
