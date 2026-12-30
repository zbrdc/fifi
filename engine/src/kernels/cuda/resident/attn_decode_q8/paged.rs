//! Operation-scoped page composition. It has one scratch owner, one stream, and one
//! immutable query.
use super::{
    AttnQ8CombineCall, AttnQ8CombineGroupsCall, AttnQ8PartialCall, AttnQ8PartialRangeCall,
    AttnQ8Shape, PAGED_SPLITS, attn_q8_part_bytes_for, paged_ints, product, rule,
};
use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, PinnedBuf,
    require_apart, require_fit,
};
use crate::kernels::kv8_cpu_attn::Kv8CpuPartial;

/// Only this owner exposes scratch to kernels. A pass borrows this scratch exclusively. Paged
/// resource planning must replace the old arena part term, not retain both.
pub(crate) struct PagedQ8Scratch {
    buffer: DeviceBuffer,
    shape: AttnQ8Shape,
    page_cells: usize,
    stream_id: Option<u64>,
}

/// One query's immutable inputs. visible_keys is a positive count, not a position.
pub(crate) struct PagedQ8Input<'a> {
    pub(crate) q: DeviceRange<'a>,
    pub(crate) visible_keys: usize,
    pub(crate) scale: f32,
}

/// A ready page's planes. Its group identity must match the next required group.
/// Producers must finish on the pass stream or be explicitly joined before push.
pub(crate) struct PagedQ8Page<'a> {
    pub(crate) group: usize,
    pub(crate) k_codes: DeviceRange<'a>,
    pub(crate) k_scales: DeviceRange<'a>,
    pub(crate) v_codes: DeviceRange<'a>,
    pub(crate) v_scales: DeviceRange<'a>,
}

/// A ready KV buffer slice `[first_key .. first_key + key_count)` has physical stride `cells`. Up
/// to `num_splits` parallel CTAs per KV head attend this slice. Examples are direct hot-pool VRAM
/// without D2D copy and a multi-split staged cold wave.
pub(crate) struct PagedQ8Range<'a> {
    pub(crate) cells: usize,
    pub(crate) first_key: usize,
    pub(crate) key_count: usize,
    pub(crate) num_splits: usize,
    pub(crate) min_keys: usize,
    pub(crate) k_codes: DeviceRange<'a>,
    pub(crate) k_scales: DeviceRange<'a>,
    pub(crate) v_codes: DeviceRange<'a>,
    pub(crate) v_scales: DeviceRange<'a>,
}

/// Each exclusive borrow starts a fresh generation, whether or not device bytes remain old. The
/// query must not be modified until this pass's queued work completes.
pub(crate) struct PagedQ8Pass<'a> {
    scratch: &'a mut PagedQ8Scratch,
    ctx: &'a CudaContext,
    stream: &'a DeviceStream,
    input: PagedQ8Input<'a>,
    next: usize,
}

impl CudaContext {
    /// Allocates exactly one full stride-128 scratch, before any page iteration.
    pub(crate) fn paged_q8_scratch(
        &self,
        shape: AttnQ8Shape,
        page_cells: usize,
    ) -> Result<PagedQ8Scratch, EngError> {
        self.ensure_usable()?;
        self.ensure_uncaptured("paged attention scratch")?;
        let bytes = PagedQ8Scratch::allocation_bytes(&shape, page_cells)?;
        Ok(PagedQ8Scratch {
            buffer: self.allocate(bytes)?,
            shape,
            page_cells,
            stream_id: None,
        })
    }
}

impl PagedQ8Scratch {
    /// The mutable borrow and one-stream binding retain the complete native stride.
    pub(crate) fn resident_workspace(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<(AttnQ8Shape, DeviceRange<'_>), EngError> {
        ctx.ensure_usable()?;
        ctx.ensure_uncaptured("resident attention scratch")?;
        ctx.check_launch_stream(stream)?;
        if self.stream_id.is_some_and(|id| id != stream.id()) {
            return Err(rule(
                "resident scratch",
                "scratch is bound to another stream",
            ));
        }
        let part = self.buffer.range(0, self.buffer.bytes())?;
        ctx.raw_range(&part)?;
        self.stream_id = Some(stream.id());
        Ok((self.shape, part))
    }

    /// The allocation and early admission use the same validated stride-128 size.
    pub(crate) fn allocation_bytes(
        shape: &AttnQ8Shape,
        page_cells: usize,
    ) -> Result<usize, EngError> {
        paged_ints(shape, page_cells, shape.cells, false)?;
        attn_q8_part_bytes_for(1, shape.n_head, shape.head_dim, PAGED_SPLITS)
    }

    /// Byte-range fit cannot establish a host store's physical strides or logical capacity.
    pub(crate) fn check_geometry(
        &self,
        kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        page_cells: usize,
    ) -> Result<(), EngError> {
        if (
            self.shape.n_kv_head,
            self.shape.head_dim,
            self.shape.cells,
            self.page_cells,
        ) != (kv_heads, head_dim, capacity, page_cells)
        {
            return Err(rule(
                "paged store",
                "scratch geometry differs from the KV store",
            ));
        }
        Ok(())
    }

    /// Binds one immutable query/scale/geometry and a single ordered stream.
    /// The private allocation plus mutable borrow excludes concurrent scratch generations.
    pub(crate) fn begin<'a>(
        &'a mut self,
        ctx: &'a CudaContext,
        stream: &'a DeviceStream,
        input: PagedQ8Input<'a>,
    ) -> Result<PagedQ8Pass<'a>, EngError> {
        ctx.ensure_usable()?;
        ctx.ensure_uncaptured("paged attention pass")?;
        ctx.check_launch_stream(stream)?;
        paged_ints(&self.shape, self.page_cells, input.visible_keys, false)?;
        if !(input.scale.is_finite() && input.scale > 0.0 && input.scale < 1e30) {
            return Err(rule("paged pass", "invalid score scale"));
        }
        if self.stream_id.is_some_and(|id| id != stream.id()) {
            return Err(rule("paged pass", "scratch is bound to another stream"));
        }
        let q_bytes = product(&[self.shape.n_head, self.shape.head_dim, 4])?;
        let part = self.buffer.range(0, self.buffer.bytes())?;
        require_fit("q", &input.q, q_bytes, 16)?;
        require_apart(
            &Claim::of("q", &input.q, q_bytes),
            &Claim::of("part", &part, part.bytes()),
        )?;
        ctx.raw_range(&input.q)?;
        ctx.raw_range(&part)?;
        self.stream_id = Some(stream.id());
        Ok(PagedQ8Pass {
            scratch: self,
            ctx,
            stream,
            input,
            next: 0,
        })
    }
}

impl PagedQ8Pass<'_> {
    fn groups(&self) -> usize {
        self.input.visible_keys.div_ceil(self.scratch.page_cells)
    }

    /// Queues exactly the next page. Shape, query, scale and local length cannot vary per push.
    pub(crate) fn push(&mut self, page: PagedQ8Page<'_>) -> Result<(), EngError> {
        if page.group != self.next || self.next >= self.groups() {
            return Err(rule(
                "paged pass",
                "duplicate, skipped or excess page group",
            ));
        }
        let cells = self.scratch.page_cells;
        let local = (self.input.visible_keys - self.next * cells).min(cells);
        let mut shape = self.scratch.shape;
        shape.cells = cells;
        self.ctx.attn_decode_q8_partial(
            self.stream,
            AttnQ8PartialCall {
                shape,
                visible_keys: local,
                group: self.next,
                scale: self.input.scale,
                q: self.input.q,
                k_codes: page.k_codes,
                k_scales: page.k_scales,
                v_codes: page.v_codes,
                v_scales: page.v_scales,
                part: self.scratch.buffer.range(0, self.scratch.buffer.bytes())?,
            },
        )?;
        self.next += 1;
        Ok(())
    }

    /// Queues a multi-split range partial directly over a KV buffer slice, advancing the pass
    /// cursor by the exact number of partial slots populated (`<= range.num_splits`).
    pub(crate) fn push_range(&mut self, range: PagedQ8Range<'_>) -> Result<usize, EngError> {
        let mut shape = self.scratch.shape;
        shape.cells = range.cells;
        let active = self.ctx.attn_decode_q8_partial_range(
            self.stream,
            AttnQ8PartialRangeCall {
                shape,
                first_key: range.first_key,
                key_count: range.key_count,
                group_offset: self.next,
                num_splits: range.num_splits,
                min_keys: range.min_keys,
                scale: self.input.scale,
                q: self.input.q,
                k_codes: range.k_codes,
                k_scales: range.k_scales,
                v_codes: range.v_codes,
                v_scales: range.v_scales,
                part: self.scratch.buffer.range(0, self.scratch.buffer.bytes())?,
            },
        )?;
        self.next += active;
        Ok(active)
    }

    /// Uploads one host-computed [`Kv8CpuPartial`] into partial slot `self.next` of the paged
    /// scratch buffer via `copy_stream` + `part_pinned`. This upload sends `16.125 KiB` for Qwen3.6
    /// instead of streaming hundreds of MiB of cold KV over PCIe. This method then joins
    /// `self.stream` to `part_done_ev` and advances `self.next += 1`.
    ///
    /// Caller guarantees `copy_stream` is already ordered after any prior pass's combine on
    /// `self.scratch` (e.g. via the current layer's `q_ready` event) and `part_pinned` is idle.
    pub(crate) fn push_host_partial(
        &mut self,
        partial: &Kv8CpuPartial,
        copy_stream: &DeviceStream,
        part_pinned: &mut PinnedBuf,
        part_done_ev: &DeviceEvent,
    ) -> Result<(), EngError> {
        let shape = self.scratch.shape;
        if self.next >= PAGED_SPLITS {
            return Err(rule("paged pass", "host partial exceeds PAGED_SPLITS"));
        }
        if partial.n_head != shape.n_head
            || partial.n_kv_head != shape.n_kv_head
            || partial.head_dim != shape.head_dim
        {
            return Err(rule(
                "paged pass",
                "host partial geometry differs from paged scratch",
            ));
        }
        let gqa = shape.n_head / shape.n_kv_head;
        let ml_stride = gqa * 2 * 4;
        let ac_stride = gqa * shape.head_dim * 4;
        let ac_base = shape.n_kv_head * PAGED_SPLITS * ml_stride;
        let (ml_per_kvh, ac_per_kvh) = partial.pack_paged_slot_payloads();
        let total_bytes = shape.n_kv_head * (ml_stride + ac_stride);
        if part_pinned.len() < total_bytes {
            return Err(rule("paged pass", "host partial pinned buffer too small"));
        }
        part_pinned.fill(total_bytes, |dst| {
            let mut off = 0usize;
            for kvh in 0..shape.n_kv_head {
                dst[off..off + ml_stride].copy_from_slice(&ml_per_kvh[kvh]);
                off += ml_stride;
                dst[off..off + ac_stride].copy_from_slice(&ac_per_kvh[kvh]);
                off += ac_stride;
            }
            Ok(())
        })?;
        let slot = self.next;
        let mut pin_off = 0usize;
        for kvh in 0..shape.n_kv_head {
            let cell = kvh * PAGED_SPLITS + slot;
            let ml_dst = self.scratch.buffer.range(cell * ml_stride, ml_stride)?;
            if let Err(err) = self
                .ctx
                .copy_from_pinned(copy_stream, part_pinned, pin_off, ml_dst)
            {
                if part_pinned.pending_stream().is_some() {
                    let _ = copy_stream.record(part_done_ev);
                }
                return Err(err);
            }
            pin_off += ml_stride;
            let ac_dst = self
                .scratch
                .buffer
                .range(ac_base + cell * ac_stride, ac_stride)?;
            if let Err(err) = self
                .ctx
                .copy_from_pinned(copy_stream, part_pinned, pin_off, ac_dst)
            {
                if part_pinned.pending_stream().is_some() {
                    let _ = copy_stream.record(part_done_ev);
                }
                return Err(err);
            }
            pin_off += ac_stride;
        }
        copy_stream.record(part_done_ev)?;
        self.stream.wait(part_done_ev)?;
        self.next += 1;
        Ok(())
    }

    /// Consumes a complete generation. Output is valid after the stream drains. No other writer may
    /// modify the query until the queued work completes.
    pub(crate) fn finish(
        self,
        proj: Option<DeviceRange<'_>>,
        out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if self.next != self.groups() {
            return Err(rule("paged pass", "incomplete page generation"));
        }
        let mut shape = self.scratch.shape;
        if proj.is_some() {
            shape.ld = product(&[shape.n_head, shape.head_dim, 2])?;
        }
        self.ctx.attn_decode_q8_combine(
            self.stream,
            AttnQ8CombineCall {
                shape,
                page_cells: self.scratch.page_cells,
                visible_keys: self.input.visible_keys,
                part: self.scratch.buffer.range(0, self.scratch.buffer.bytes())?,
                proj,
                out,
            },
        )
    }

    /// Combines all partial slots populated by `push_range` calls in index order.
    pub(crate) fn finish_ranges(
        self,
        proj: Option<DeviceRange<'_>>,
        out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if self.next == 0 || self.next > PAGED_SPLITS {
            return Err(rule("paged pass", "empty or oversized range generation"));
        }
        let mut shape = self.scratch.shape;
        if proj.is_some() {
            shape.ld = product(&[shape.n_head, shape.head_dim, 2])?;
        }
        self.ctx.attn_decode_q8_combine_groups(
            self.stream,
            AttnQ8CombineGroupsCall {
                shape,
                num_groups: self.next,
                part: self.scratch.buffer.range(0, self.scratch.buffer.bytes())?,
                proj,
                out,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_gqa_allocation_bytes_scales_with_head_group() {
        let g4_d256 = AttnQ8Shape {
            m: 1,
            n_head: 8,
            n_kv_head: 2,
            head_dim: 256,
            cells: 256,
            ld: 0,
        };
        assert_eq!(
            PagedQ8Scratch::allocation_bytes(&g4_d256, 256).unwrap(),
            8 * PAGED_SPLITS * (256 + 2) * 4
        );

        let g8_d128 = AttnQ8Shape {
            m: 1,
            n_head: 16,
            n_kv_head: 2,
            head_dim: 128,
            cells: 256,
            ld: 0,
        };
        assert_eq!(
            PagedQ8Scratch::allocation_bytes(&g8_d128, 256).unwrap(),
            16 * PAGED_SPLITS * (128 + 2) * 4
        );

        // MiniCPM5 geometry (G = 16, D = 128): must scale by n_head = 16 * kv, not 8 * kv.
        let g16_d128 = AttnQ8Shape {
            m: 1,
            n_head: 32,
            n_kv_head: 2,
            head_dim: 128,
            cells: 256,
            ld: 0,
        };
        let bytes_g16 = PagedQ8Scratch::allocation_bytes(&g16_d128, 256).unwrap();
        assert_eq!(bytes_g16, 32 * PAGED_SPLITS * (128 + 2) * 4);
        assert_eq!(
            bytes_g16,
            2 * PagedQ8Scratch::allocation_bytes(&g8_d128, 256).unwrap()
        );
        let g4_d128 = AttnQ8Shape {
            head_dim: 128,
            ..g4_d256
        };
        assert_eq!(
            PagedQ8Scratch::allocation_bytes(&g4_d128, 256).unwrap(),
            8 * PAGED_SPLITS * (128 + 2) * 4
        );
        let g8_d256 = AttnQ8Shape {
            n_head: 16,
            n_kv_head: 2,
            head_dim: 256,
            cells: 256,
            m: 1,
            ld: 0,
        };
        assert_eq!(
            PagedQ8Scratch::allocation_bytes(&g8_d256, 256).unwrap(),
            16 * PAGED_SPLITS * (256 + 2) * 4
        );

        for bad in [
            AttnQ8Shape {
                head_dim: 256,
                ..g16_d128
            },
            AttnQ8Shape {
                n_head: 12,
                n_kv_head: 2,
                head_dim: 128,
                cells: 256,
                m: 1,
                ld: 0,
            },
            AttnQ8Shape {
                n_head: 13,
                n_kv_head: 2,
                head_dim: 128,
                cells: 256,
                m: 1,
                ld: 0,
            },
            AttnQ8Shape {
                n_head: 0,
                n_kv_head: 2,
                head_dim: 128,
                cells: 256,
                m: 1,
                ld: 0,
            },
            AttnQ8Shape {
                n_head: 8,
                n_kv_head: 0,
                head_dim: 128,
                cells: 256,
                m: 1,
                ld: 0,
            },
            AttnQ8Shape {
                n_head: 520,
                n_kv_head: 65,
                head_dim: 128,
                cells: 256,
                m: 1,
                ld: 0,
            },
            AttnQ8Shape {
                head_dim: 64,
                ..g4_d256
            },
            AttnQ8Shape { m: 2, ..g4_d256 },
        ] {
            assert!(
                PagedQ8Scratch::allocation_bytes(&bad, 256).is_err(),
                "expected invalid paged geometry rejection for {bad:?}"
            );
        }
    }
}
