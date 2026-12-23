//! Where the scratch of a step comes from.
//!
//! A model declares its scratch once, as a function of an [`Alloc`]. Run with [`OnDevice`] (CUDA)
//! or [`OnMetal`] (Metal), the declaration allocates the buffers. Run with [`Count`], the
//! declaration only adds up their bytes. Thus the memory plan of a load cannot drift from what the
//! load then allocates.

use std::cell::Cell;
#[cfg(feature = "native-cuda")]
use std::cell::RefCell;
#[cfg(feature = "native-cuda")]
use std::rc::Rc;

use super::delta::DeltaRows;
use super::rows::{DefaultBuffer, DefaultDevice, Rows, q8};
#[cfg(feature = "native-cuda")]
use super::stepper::ShortlistIo;
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::family::mem::resource_ledger::{
    ResourceCategory, VmmAdmission, worker_set::WorkerBacking,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{
    ArenaBacking, ArenaPlan, ArenaTensor, CudaContext, DeviceBuffer, DeviceStream, plan_arena,
};
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::kernels::metal::{DeviceBuffer as MetalBuffer, MetalContext};
#[cfg(feature = "native-vulkan")]
use crate::kernels::vulkan::{VulkanBuffer, VulkanContext, VulkanFrame};

/// Bytes of the device shortlist scratch (pinned to `kernels::cuda::resident::shortlist::MASS_SCRATCH_BYTES`).
const SHORTLIST_SCRATCH_BYTES: usize = 3056;
#[cfg(feature = "native-cuda")]
const _: () = assert!(
    SHORTLIST_SCRATCH_BYTES == crate::kernels::cuda::resident::shortlist::MASS_SCRATCH_BYTES
);

fn product_q8_bytes(width: usize, rows: usize) -> Result<usize, EngError> {
    if width == 0 {
        return Ok(size_of::<f32>());
    }
    let k = width
        .checked_next_multiple_of(256)
        .ok_or_else(|| EngError::BadRequest("the q8_1 scratch width overflows".to_owned()))?;
    #[cfg(feature = "native-cuda")]
    {
        crate::kernels::cuda::prefill::gemm_q::gemm_q_act_bytes(k, rows)
    }
    #[cfg(not(feature = "native-cuda"))]
    {
        product_q8_bytes_portable(k, rows)
    }
}

/// Returns the byte count of the CUDA kernel-layout authority for shapes it accepts. Those shapes
/// have a rounded `k` in 64..=32_768 and rows in 1..=4_096, for devices without such an authority
/// of their own. This function does not enforce that domain. The authority refuses a wider `k`
/// or more rows, and this function returns their size. Because `k` is already a multiple of 256,
/// the 128-wide block padding from the authority is a no-op here. The CUDA tests pin the two
/// against each other.
#[cfg(any(not(feature = "native-cuda"), test))]
fn product_q8_bytes_portable(k: usize, rows: usize) -> Result<usize, EngError> {
    if rows == 0 {
        return Err(EngError::BadRequest(
            "product_q8_bytes requires rows >= 1".to_owned(),
        ));
    }
    let rows_pad = rows
        .checked_add(15)
        .map(|v| v & !15)
        .ok_or_else(|| EngError::BadRequest("the q8_1 scratch size overflows".to_owned()))?;
    let qs = k
        .checked_mul(rows)
        .ok_or_else(|| EngError::BadRequest("the q8_1 scratch size overflows".to_owned()))?;
    let ds = (k / 128)
        .checked_mul(8)
        .and_then(|v| v.checked_mul(rows_pad))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::BadRequest("the q8_1 scratch size overflows".to_owned()))?;
    qs.checked_add(ds)
        .ok_or_else(|| EngError::BadRequest("the q8_1 scratch size overflows".to_owned()))
}

pub(crate) trait Alloc {
    type Buf;

    /// `bytes` bytes whose content the step writes before it reads.
    fn bytes(&self, bytes: usize) -> Result<Self::Buf, EngError>;

    /// `bytes` zero bytes.
    fn zeroed(&self, bytes: usize) -> Result<Self::Buf, EngError>;

    /// `count` f32 values.
    fn floats(&self, count: usize) -> Result<Self::Buf, EngError> {
        let bytes = count.checked_mul(size_of::<f32>()).ok_or_else(|| {
            EngError::BadRequest(format!("scratch float byte count overflows usize: {count}"))
        })?;
        self.bytes(bytes)
    }

    /// The q8_1 rows of `rows` rows of `width` values.
    fn q8(&self, width: usize, rows: usize) -> Result<Self::Buf, EngError> {
        self.bytes(q8(width, rows))
    }
}

/// Phase-scoped allocator extension backed by the shared [`plan_arena`]
/// lifetime packer. Tensors in disjoint `[first..=last]` phases share physical device backing
/// while tensors with overlapping phases are guaranteed disjoint (`ARENA_ALIGN`-aligned).
#[cfg(feature = "native-cuda")]
pub(crate) trait PhasedAlloc: Alloc {
    fn in_phase<R>(
        &self,
        first: usize,
        last: usize,
        f: impl FnOnce(&Self) -> Result<R, EngError>,
    ) -> Result<R, EngError>;
}

/// Counts and packs phased scratch allocations via [`ArenaCount`], returning total packed bytes.
#[cfg(feature = "native-cuda")]
pub(crate) fn plan<P>(
    declare: impl FnOnce(&ArenaCount) -> Result<P, EngError>,
) -> Result<u64, EngError> {
    let count = ArenaCount::default();
    declare(&count)?;
    count.total()
}

/// Plans and materializes a phased scratch arena on `$ctx` from a single declaration expression,
/// guaranteeing by construction that planning and device allocation declare identical tensors.
#[cfg(feature = "native-cuda")]
macro_rules! alloc_phased {
    ($ctx:expr, |$a:ident| $body:expr) => {
        $crate::family::step::scratch::alloc_phased!($ctx, None, |$a| $body)
    };
    ($ctx:expr, $admission:expr, |$a:ident| $body:expr) => {{
        (|| -> Result<_, $crate::EngError> {
            let __count = $crate::family::step::scratch::ArenaCount::default();
            {
                let $a = &__count;
                let _ = ($body)?;
            }
            let __arena = $crate::family::step::scratch::ArenaOnDevice::from_count(
                $ctx, &__count, $admission,
            )?;
            let __built = {
                let $a = &__arena;
                ($body)?
            };
            let _ = __arena.finish()?;
            Ok(__built)
        })()
    }};
}

/// Records declared scratch buffers and their `[first..=last]` lifetime phases, then computes
/// the exact packed arena layout via [`plan_arena`]. Zero-byte declarations (such as cardless
/// admission with `fixup = 0`) are preserved as `None` slots that materialize as empty buffers
/// without entering `plan_arena`.
#[cfg(feature = "native-cuda")]
pub(crate) struct ArenaCount {
    phase: Cell<(usize, usize)>,
    entries: RefCell<Vec<Option<ArenaTensor>>>,
}

#[cfg(feature = "native-cuda")]
impl Default for ArenaCount {
    fn default() -> Self {
        Self {
            phase: Cell::new((0, usize::MAX)),
            entries: RefCell::new(Vec::new()),
        }
    }
}

#[cfg(feature = "native-cuda")]
impl ArenaCount {
    fn push(&self, bytes: usize) {
        if bytes == 0 {
            self.entries.borrow_mut().push(None);
            return;
        }
        let (first, last) = self.phase.get();
        self.entries
            .borrow_mut()
            .push(Some(ArenaTensor { bytes, first, last }));
    }

    fn non_zero_tensors(&self) -> Vec<ArenaTensor> {
        self.entries.borrow().iter().flatten().copied().collect()
    }

    /// Solves the greedy-by-size lifetime arena layout for all recorded non-zero allocations.
    pub(crate) fn plan(&self) -> Result<ArenaPlan, EngError> {
        plan_arena(&self.non_zero_tensors())
    }

    /// Total packed physical bytes of the arena (`plan()?.total`).
    pub(crate) fn total(&self) -> Result<u64, EngError> {
        Ok(self.plan()?.total as u64)
    }

    /// Sum of individual logical allocation sizes before lifetime aliasing.
    #[cfg(test)]
    pub(crate) fn unaliased_total(&self) -> u64 {
        self.entries
            .borrow()
            .iter()
            .flatten()
            .fold(0u64, |acc, t| acc.saturating_add(t.bytes as u64))
    }

    /// Recorded non-zero tensors for invariant tests.
    #[cfg(test)]
    pub(crate) fn tensors(&self) -> Vec<ArenaTensor> {
        self.non_zero_tensors()
    }
}

#[cfg(feature = "native-cuda")]
impl Alloc for ArenaCount {
    type Buf = ();

    fn bytes(&self, bytes: usize) -> Result<(), EngError> {
        self.push(bytes);
        Ok(())
    }

    fn zeroed(&self, bytes: usize) -> Result<(), EngError> {
        if bytes == 0 {
            self.entries.borrow_mut().push(None);
            return Ok(());
        }
        // Load-time-zeroed buffers retain their zeroed invariant across the entire step (e.g.
        // `moe::Scratch::status`, which routers only `atomicOr` into), so pin them to full
        // `(0, usize::MAX)` lifetime regardless of the enclosing phase.
        self.entries.borrow_mut().push(Some(ArenaTensor {
            bytes,
            first: 0,
            last: usize::MAX,
        }));
        Ok(())
    }
}

#[cfg(feature = "native-cuda")]
impl PhasedAlloc for ArenaCount {
    fn in_phase<R>(
        &self,
        first: usize,
        last: usize,
        f: impl FnOnce(&Self) -> Result<R, EngError>,
    ) -> Result<R, EngError> {
        let prev = self.phase.replace((first, last));
        let res = f(self);
        self.phase.set(prev);
        res
    }
}

/// Materializes a planned [`ArenaPlan`] as one physical
/// [`DeviceBuffer`] backing and hands out [`DeviceBuffer::arena_slice`] views in declaration order.
#[cfg(feature = "native-cuda")]
pub(crate) struct ArenaOnDevice<'a> {
    ctx: &'a CudaContext,
    backing: Rc<ArenaBacking>,
    slots: Vec<Option<(usize, usize)>>,
    cursor: Cell<usize>,
}

#[cfg(feature = "native-cuda")]
impl<'a> ArenaOnDevice<'a> {
    pub(crate) fn from_count(
        ctx: &'a CudaContext,
        count: &ArenaCount,
        admission: Option<&VmmAdmission>,
    ) -> Result<Self, EngError> {
        let entries = count.entries.borrow();
        let non_zero: Vec<ArenaTensor> = entries.iter().flatten().copied().collect();
        let plan = plan_arena(&non_zero)?;
        // Only join an admission passed by this step. Taking a new snapshot here would
        // include the KV state that the stepper must later account for separately.
        let mut credit = if let Some(admission) = admission.filter(|_| plan.total != 0) {
            ctx.require_uncached_backing()?;
            Some(WorkerBacking::step(
                admission,
                ResourceCategory::ExecutionWorkspace,
                plan.total as u64,
            )?)
        } else {
            None
        };
        let buffer = if plan.total == 0 {
            ctx.empty_buffer()?
        } else {
            ctx.allocate(plan.total)?
        };
        if let Some(charge) = &mut credit {
            charge.commit(buffer.physical_device_bytes() as u64)?;
        }
        let backing = Rc::new(ArenaBacking {
            buffer,
            _credit: credit,
        });
        let mut offset_iter = plan.offsets.into_iter();
        let slots = entries
            .iter()
            .map(|entry| entry.map(|t| (offset_iter.next().expect("plan offset"), t.bytes)))
            .collect();
        Ok(Self {
            ctx,
            backing,
            slots,
            cursor: Cell::new(0),
        })
    }

    fn next_slice(&self, bytes: usize) -> Result<DeviceBuffer, EngError> {
        let idx = self.cursor.get();
        let Some(&slot) = self.slots.get(idx) else {
            return Err(EngError::BadRequest(format!(
                "scratch arena replay exceeded planned tensor count ({})",
                self.slots.len()
            )));
        };
        match slot {
            None => {
                if bytes != 0 {
                    return Err(EngError::BadRequest(format!(
                        "scratch arena tensor {idx} size mismatch: planned 0 bytes, requested {bytes} bytes"
                    )));
                }
                self.cursor.set(idx + 1);
                self.ctx.empty_buffer()
            }
            Some((offset, expected)) => {
                if expected != bytes {
                    return Err(EngError::BadRequest(format!(
                        "scratch arena tensor {idx} size mismatch: planned {expected} bytes, requested {bytes} bytes"
                    )));
                }
                self.cursor.set(idx + 1);
                DeviceBuffer::arena_slice(&self.backing, offset, bytes)
            }
        }
    }

    /// Confirms every planned tensor was materialized and returns the owning backing allocation.
    pub(crate) fn finish(self) -> Result<Rc<ArenaBacking>, EngError> {
        let used = self.cursor.get();
        if used != self.slots.len() {
            return Err(EngError::BadRequest(format!(
                "scratch arena materialized {used} tensors, expected {}",
                self.slots.len()
            )));
        }
        Ok(self.backing)
    }
}

#[cfg(feature = "native-cuda")]
impl Alloc for ArenaOnDevice<'_> {
    type Buf = DeviceBuffer;

    fn bytes(&self, bytes: usize) -> Result<DeviceBuffer, EngError> {
        self.next_slice(bytes)
    }

    fn zeroed(&self, bytes: usize) -> Result<DeviceBuffer, EngError> {
        let buf = self.next_slice(bytes)?;
        if bytes > 0 {
            let stream = self.ctx.stream()?;
            buf.zero_at(&stream, 0, bytes)?;
            stream.synchronize()?;
        }
        Ok(buf)
    }
}

#[cfg(feature = "native-cuda")]
impl PhasedAlloc for ArenaOnDevice<'_> {
    fn in_phase<R>(
        &self,
        _first: usize,
        _last: usize,
        f: impl FnOnce(&Self) -> Result<R, EngError>,
    ) -> Result<R, EngError> {
        f(self)
    }
}

/// Allocates on a CUDA device context.
#[cfg(feature = "native-cuda")]
pub(crate) struct OnDevice<'a>(pub(crate) &'a CudaContext);

#[cfg(feature = "native-cuda")]
impl Alloc for OnDevice<'_> {
    type Buf = DeviceBuffer;

    fn bytes(&self, bytes: usize) -> Result<DeviceBuffer, EngError> {
        self.0.allocate(bytes)
    }

    fn zeroed(&self, bytes: usize) -> Result<DeviceBuffer, EngError> {
        let buf = self.0.allocate(bytes)?;
        let stream = self.0.stream()?;
        buf.zero_at(&stream, 0, bytes)?;
        stream.synchronize()?;
        Ok(buf)
    }
}

/// Allocates on a Metal device context.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) struct OnMetal<'a>(pub(crate) &'a MetalContext);

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
impl Alloc for OnMetal<'_> {
    type Buf = MetalBuffer;

    fn bytes(&self, bytes: usize) -> Result<MetalBuffer, EngError> {
        self.0.allocate(bytes)
    }

    fn zeroed(&self, bytes: usize) -> Result<MetalBuffer, EngError> {
        // `inference_metal_buffer_new` zero-fills newly allocated shared Metal buffers
        // via `std::memset`, so `allocate` avoids a second heap buffer, zero-fill, and copy.
        self.0.allocate(bytes)
    }
}

/// Allocates device-local scratch buffers on a Vulkan device context, reusing one frame for
/// zero-fills.
#[cfg(feature = "native-vulkan")]
pub(crate) struct OnVulkan<'a>(pub(crate) &'a VulkanContext, pub(crate) &'a VulkanFrame);

#[cfg(feature = "native-vulkan")]
impl Alloc for OnVulkan<'_> {
    type Buf = VulkanBuffer;

    fn bytes(&self, bytes: usize) -> Result<VulkanBuffer, EngError> {
        // Vulkan rejects zero-byte buffers, so clamp zero declarations to 4 bytes.
        VulkanBuffer::device_local(self.0, (bytes as u64).max(4))
    }

    fn zeroed(&self, bytes: usize) -> Result<VulkanBuffer, EngError> {
        let buffer = self.bytes(bytes)?;
        buffer.zero(self.1)?;
        Ok(buffer)
    }
}

/// Hands out zero bytes wherever the inner allocator would hand out unwritten ones.
pub(crate) struct Zeroed<A>(pub(crate) A);

impl<A: Alloc> Alloc for Zeroed<A> {
    type Buf = A::Buf;

    fn bytes(&self, bytes: usize) -> Result<A::Buf, EngError> {
        self.0.zeroed(bytes)
    }

    fn zeroed(&self, bytes: usize) -> Result<A::Buf, EngError> {
        self.0.zeroed(bytes)
    }
}

/// Adds up the bytes a declaration asks for and allocates nothing.
#[derive(Default)]
pub(crate) struct Count(Cell<u64>);

impl Count {
    pub(crate) fn total(&self) -> u64 {
        self.0.get()
    }

    fn add(&self, bytes: usize) {
        self.0.set(self.0.get().saturating_add(bytes as u64));
    }
}

impl Alloc for Count {
    type Buf = ();

    fn bytes(&self, bytes: usize) -> Result<(), EngError> {
        self.add(bytes);
        Ok(())
    }

    fn zeroed(&self, bytes: usize) -> Result<(), EngError> {
        self.add(bytes);
        Ok(())
    }
}

/// The widths of the rows of a step, in values per token row.
#[derive(Clone, Copy)]
pub(crate) struct Widths {
    /// Token rows of one chunk.
    pub(crate) rows: usize,
    pub(crate) hidden: usize,
    /// Residual streams a token row carries.
    pub(crate) streams: usize,
    /// The widest strided row a mixer's projections write.
    pub(crate) proj: usize,
    /// The widest convolved row.
    pub(crate) conv: usize,
    /// The widest row a mixer reads back before its output projection.
    pub(crate) read: usize,
    /// The widest input of a batched product (0 for devices without a batched q8_1 product).
    pub(crate) product: usize,
    pub(crate) vocab: usize,
    /// Bytes of the batched product's fix-up words on the device.
    pub(crate) fixup: usize,
}

/// The rows every step uses. This struct keeps the residual pair, normed branch input, and mixer
/// rows. It also keeps batched-product scratch, the logits row, and shortlist scratch.
pub(crate) struct Core<B = DefaultBuffer> {
    pub(crate) resid: [B; 2],
    /// Which plane of the pair holds the residual.
    pub(crate) cur: Cell<usize>,
    /// True for a plain forward branch in `forward_out` deferred to fold into the next layer's
    /// mixer RMSNorm (`add_rmsnorm`). Deferral skips a standalone `row_add_kernel` launch.
    pub(crate) pending_forward_delta: Cell<bool>,
    pub(crate) normed: B,
    pub(crate) normed_q8: B,
    /// The mixer output rows and the feed-forward output rows, hidden wide.
    pub(crate) mix_out: B,
    pub(crate) forward_out: B,
    pub(crate) proj: B,
    pub(crate) conv_out: B,
    pub(crate) read: B,
    pub(crate) read_q8: B,
    pub(crate) product_q8: B,
    pub(crate) fixup: B,
    pub(crate) logits: B,
    pub(crate) shortlist: B,
    /// Packed `u32` grammar bitmask staging buffer (`ceil(vocab/32) * 4` bytes, aliased with
    /// mixer scratch in phased arenas so it adds 0 bytes of persistent VRAM).
    pub(crate) logit_mask: B,
}

fn logit_mask_bytes(vocab: usize) -> usize {
    vocab.max(1).div_ceil(32) * size_of::<u32>()
}

impl<B> Core<B> {
    pub(crate) fn new<A: Alloc<Buf = B>>(a: &A, w: Widths) -> Result<Self, EngError> {
        if w.vocab == 0 {
            return Err(EngError::BadRequest("core requires vocab >= 1".to_owned()));
        }
        let n = w.rows;
        let stream_rows = n * w.streams * w.hidden;
        // The rows a mixer reads back serve the quantized matvec and the batched product.
        let read_q8 = q8(w.read, n).max(product_q8_bytes(w.read, n)?);
        Ok(Self {
            resid: [a.floats(stream_rows)?, a.floats(stream_rows)?],
            cur: Cell::new(0),
            pending_forward_delta: Cell::new(false),
            normed: a.floats(n * w.hidden)?,
            normed_q8: a.q8(w.hidden, n)?,
            mix_out: a.floats(n * w.hidden)?,
            forward_out: a.floats(n * w.hidden)?,
            proj: a.floats(n * w.proj)?,
            conv_out: a.floats(n * w.conv)?,
            read: a.floats(n * w.read)?,
            read_q8: a.bytes(read_q8)?,
            product_q8: a.bytes(product_q8_bytes(w.product, n)?)?,
            fixup: a.bytes(w.fixup)?,
            logits: a.floats(w.vocab)?,
            shortlist: a.bytes(SHORTLIST_SCRATCH_BYTES)?,
            logit_mask: a.bytes(logit_mask_bytes(w.vocab))?,
        })
    }

    /// Like [`Self::new`], tagging persistent core buffers with `phases[0]`, mixer-only buffers
    /// (`proj`, `conv_out`, `read`, `logit_mask`) with `phases[1]`, and `read_q8` with `phases[2]`
    /// so disjoint execution phases can alias inside a shared [`ArenaOnDevice`].
    #[cfg(feature = "native-cuda")]
    pub(crate) fn new_phased<A: PhasedAlloc<Buf = B>>(
        a: &A,
        w: Widths,
        [persistent, mixer, read_q8_phase]: [(usize, usize); 3],
    ) -> Result<Self, EngError> {
        if w.vocab == 0 {
            return Err(EngError::BadRequest("core requires vocab >= 1".to_owned()));
        }
        let n = w.rows;
        let stream_rows = n * w.streams * w.hidden;
        let read_q8_bytes = q8(w.read, n).max(product_q8_bytes(w.read, n)?);
        let (resid, normed, normed_q8, mix_out, forward_out, product_q8, fixup, logits, shortlist) =
            a.in_phase(persistent.0, persistent.1, |a| {
                Ok((
                    [a.floats(stream_rows)?, a.floats(stream_rows)?],
                    a.floats(n * w.hidden)?,
                    a.q8(w.hidden, n)?,
                    a.floats(n * w.hidden)?,
                    a.floats(n * w.hidden)?,
                    a.bytes(product_q8_bytes(w.product, n)?)?,
                    a.bytes(w.fixup)?,
                    a.floats(w.vocab)?,
                    a.bytes(SHORTLIST_SCRATCH_BYTES)?,
                ))
            })?;
        // `logit_mask` is only uploaded/read after `decode_to_logits` finishes all layers, so
        // placing it in `mixer` keeps it strictly disjoint from persistent `logits` and
        // `shortlist` while aliasing with FFN/MLA scratch at zero extra arena bytes.
        let (proj, conv_out, read, logit_mask) = a.in_phase(mixer.0, mixer.1, |a| {
            Ok((
                a.floats(n * w.proj)?,
                a.floats(n * w.conv)?,
                a.floats(n * w.read)?,
                a.bytes(logit_mask_bytes(w.vocab))?,
            ))
        })?;
        let read_q8 = a.in_phase(read_q8_phase.0, read_q8_phase.1, |a| a.bytes(read_q8_bytes))?;
        Ok(Self {
            resid,
            cur: Cell::new(0),
            pending_forward_delta: Cell::new(false),
            normed,
            normed_q8,
            mix_out,
            forward_out,
            proj,
            conv_out,
            read,
            read_q8,
            product_q8,
            fixup,
            logits,
            shortlist,
            logit_mask,
        })
    }

    /// Minimal [`Core`] for a depth-attention model whose visits mix and norm their own branch
    /// inputs (`Site::DepthAttention` with `norms: [None, None]`): allocates `mix_out` and
    /// `forward_out` for `rows * hidden` floats and minimal placeholders for unused planes.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn new_depth_only<A: Alloc<Buf = B>>(
        a: &A,
        rows: usize,
        hidden: usize,
    ) -> Result<Self, EngError> {
        let word = size_of::<f32>();
        let branch = rows * hidden;
        Ok(Self {
            resid: [a.bytes(word)?, a.bytes(word)?],
            cur: Cell::new(0),
            pending_forward_delta: Cell::new(false),
            normed: a.bytes(word)?,
            normed_q8: a.bytes(word)?,
            mix_out: a.floats(branch)?,
            forward_out: a.floats(branch)?,
            proj: a.bytes(word)?,
            conv_out: a.bytes(word)?,
            read: a.bytes(word)?,
            read_q8: a.bytes(word)?,
            product_q8: a.bytes(word)?,
            fixup: a.bytes(word)?,
            logits: a.bytes(word)?,
            shortlist: a.bytes(word)?,
            logit_mask: a.bytes(word)?,
        })
    }

    /// The normed input rows of a branch for device `D`.
    pub(crate) fn normed_rows_for<D: super::rows::Device<Buffer = B>>(&self) -> Rows<'_, D> {
        Rows::both(&self.normed_q8, &self.normed)
    }

    /// The rows of a delta-rule visit for device `D`.
    pub(crate) fn delta_rows_for<D: super::rows::Device<Buffer = B>>(&self) -> DeltaRows<'_, D> {
        DeltaRows {
            input: self.normed_rows_for::<D>(),
            proj: &self.proj,
            conv_out: &self.conv_out,
            read: Rows::both(&self.read_q8, &self.read),
            out: &self.mix_out,
            channel: None,
        }
    }
}

impl Core<DefaultBuffer> {
    /// The normed input rows of a branch.
    pub(crate) fn normed_rows(&self) -> Rows<'_, DefaultDevice> {
        self.normed_rows_for::<DefaultDevice>()
    }

    /// The rows of a delta-rule visit.
    pub(crate) fn delta_rows(&self) -> DeltaRows<'_, DefaultDevice> {
        self.delta_rows_for::<DefaultDevice>()
    }
}

#[cfg(feature = "native-cuda")]
impl Core<DeviceBuffer> {
    /// Device ranges for logits readback and host-equal shortlist sampling.
    pub(crate) fn shortlist_io<'a>(
        &'a self,
        ctx: &'a CudaContext,
        stream: &'a DeviceStream,
        vocab: usize,
    ) -> ShortlistIo<'a> {
        ShortlistIo {
            ctx,
            stream,
            logits: self
                .logits
                .range(0, self.logits.bytes())
                .expect("core logits buffer range is valid"),
            scratch: self
                .shortlist
                .range(0, self.shortlist.bytes())
                .expect("core shortlist buffer range is valid"),
            logit_mask: Some(
                self.logit_mask
                    .range(0, self.logit_mask.bytes())
                    .expect("core logit_mask buffer range is valid"),
            ),
            vocab,
        }
    }
}

/// Optional QSA sparse-attention indexer scratch dimensions for a shared `LoopStep` arena.
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopStepIndexerDims {
    pub(crate) heads: usize,
    pub(crate) dim: usize,
    pub(crate) cap_blocks: usize,
    pub(crate) budget_blocks: usize,
    pub(crate) max_cap_blocks: usize,
    pub(crate) max_budget_blocks: usize,
}

/// Optional DSA sparse-attention scratch geometry for a shared `LoopStep` arena.
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LoopStepDsaDims {
    pub(crate) dsa_heads: usize,
    pub(crate) dsa_head_dim: usize,
    pub(crate) dsa_topk: usize,
    pub(crate) max_ctx: usize,
}

#[cfg(feature = "native-cuda")]
impl LoopStepDsaDims {
    /// Builds DSA scratch dimensions for `cache_rows`, or `None` for non-DSA steps.
    pub(crate) fn from_dsa(
        dsa_dims: Option<super::attend::dsa::Dims>,
        cache_rows: usize,
    ) -> Option<Self> {
        dsa_dims.map(|d| Self {
            dsa_heads: d.dsa_heads,
            dsa_head_dim: d.dsa_head_dim,
            dsa_topk: d.dsa_topk,
            max_ctx: cache_rows,
        })
    }
}

/// Optional channel-decay DeltaNet scratch geometry (`RuleNames::Channels`).
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChannelDeltaScratchSpec {
    pub(crate) time_step_rank: usize,
    pub(crate) heads: usize,
    pub(crate) width: usize,
}

/// Optional latent-attention scratch geometry (`Scoring::Latent`).
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LatentScratchSpec {
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) key_dim: usize,
    pub(crate) rank: usize,
    pub(crate) rot_dims: usize,
    pub(crate) query_rank: usize,
}

/// Optional gated multi-stream hyper-connection scratch dimensions for a shared `LoopStep` arena.
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopStepGatedDims {
    pub(crate) branches: usize,
    pub(crate) rank: usize,
}

/// Optional n-gram PLE input-row scratch dimensions for a shared `LoopStep` arena.
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopStepNgramDims {
    pub(crate) branches: usize,
    pub(crate) embed: usize,
    pub(crate) rows_per_token: usize,
    pub(crate) row_bytes: usize,
}

/// Shape and feature specification for a shared `LoopStep` CUDA execution scratch arena.
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
pub(crate) struct LoopStepScratchSpec {
    pub(crate) rows: usize,
    pub(crate) hidden: usize,
    pub(crate) streams: usize,
    pub(crate) ff: usize,
    pub(crate) proj_width: usize,
    pub(crate) conv_width: usize,
    pub(crate) value_width: usize,
    pub(crate) q_width: usize,
    pub(crate) kv_width: usize,
    pub(crate) vocab: usize,
    pub(crate) fixup: usize,
    pub(crate) q8_kv: bool,
    pub(crate) mixed_site: bool,
    pub(crate) channel_delta: Option<ChannelDeltaScratchSpec>,
    pub(crate) latent: Option<LatentScratchSpec>,
    pub(crate) indexer: Option<LoopStepIndexerDims>,
    pub(crate) dsa: Option<LoopStepDsaDims>,
    pub(crate) moe: Option<super::moe::Dims>,
    pub(crate) gated: Option<LoopStepGatedDims>,
    pub(crate) ngram: Option<LoopStepNgramDims>,
    pub(crate) ungated_moe: Option<super::moe_ungated::LoopStepUngatedMoeDims>,
}

/// Optional gated multi-stream hyper-connection scratch buffers (`input` aliases `core.normed`).
#[cfg(feature = "native-cuda")]
pub(crate) struct LoopStepGatedRows<B = DeviceBuffer> {
    pub(crate) gate: B,
    pub(crate) normed: B,
    pub(crate) low: B,
    pub(crate) mix: B,
}

/// Optional n-gram PLE input-row scratch buffers for a chunk walk.
#[cfg(feature = "native-cuda")]
pub(crate) struct LoopStepNgramRows<B = DeviceBuffer> {
    pub(crate) raw: B,
    pub(crate) rows: B,
    pub(crate) keys: B,
    pub(crate) projected: B,
    pub(crate) gated: B,
    pub(crate) normed: B,
    pub(crate) update: B,
}

/// Optional multi-stream mixed-site scratch buffers (`Site::Mixed`).
#[cfg(feature = "native-cuda")]
pub(crate) struct LoopStepMixedSiteRows<B = DeviceBuffer> {
    pub(crate) branch: B,
    pub(crate) post: B,
    pub(crate) comb: B,
    pub(crate) head: B,
}

/// Optional latent-attention scratch buffers (`Scoring::Latent`).
#[cfg(feature = "native-cuda")]
pub(crate) struct LoopStepLatentRows<B = DeviceBuffer> {
    pub(crate) query_low: B,
    pub(crate) query_low_q8: B,
    pub(crate) query: B,
    pub(crate) latent: B,
    pub(crate) absorbed: B,
    pub(crate) part: B,
    pub(crate) mixed: B,
    pub(crate) attended: B,
    pub(crate) gate: B,
    pub(crate) gated: B,
}

/// Optional channel-decay DeltaNet scratch buffers (`RuleNames::Channels`).
#[cfg(feature = "native-cuda")]
pub(crate) struct LoopStepChannelDeltaRows<B = DeviceBuffer> {
    pub(crate) low: B,
    pub(crate) decay_in: B,
    pub(crate) decay: B,
    pub(crate) gate_in: B,
    pub(crate) beta: B,
    pub(crate) delta: B,
    pub(crate) strengths: B,
}

/// Optional QSA sparse-attention indexer scratch buffers (`queries`, `scores`, `chosen`).
#[cfg(feature = "native-cuda")]
pub(crate) struct LoopStepIndexerRows<B = DeviceBuffer> {
    pub(crate) queries: B,
    pub(crate) scores: B,
    pub(crate) chosen: B,
}

/// Optional DSA sparse-attention scratch buffers (`q`, `attended`, and `attended_q8` reuse
/// `q_out`, `attn_out`, and `q8a` in the same mixer phase).
#[cfg(feature = "native-cuda")]
pub(crate) struct LoopStepDsaRows<B = DeviceBuffer> {
    pub(crate) k: B,
    pub(crate) v: B,
    pub(crate) q_in_norm: B,
    pub(crate) q_in_norm_q8: B,
    pub(crate) q_idx: B,
    pub(crate) w_idx: B,
    pub(crate) k_raw: B,
    pub(crate) k_idx: B,
    pub(crate) scores: B,
    pub(crate) selected: B,
}

/// Transient execution scratch buffers for a shared `LoopStep` CUDA runner.
/// Covers base rows, optional mixed-site, channel-decay DeltaNet, QSA indexer, and MoE scratch.
/// One lifetime-aliased `LoopArena` slab backs all buffers.
#[cfg(feature = "native-cuda")]
pub(crate) struct LoopStepScratch<B = DeviceBuffer> {
    pub(crate) core: Core<B>,
    pub(crate) streams: B,
    pub(crate) routed: B,
    pub(crate) router_normed: B,
    pub(crate) router_q8: B,
    pub(crate) router_logits: B,
    pub(crate) route_cell: B,
    pub(crate) attn_out: B,
    pub(crate) gu: B,
    pub(crate) act: B,
    pub(crate) q_out: B,
    pub(crate) q8a: B,
    pub(crate) q8f: B,
    pub(crate) part: B,
    pub(crate) kv_q8: Option<(B, B)>,
    pub(crate) mixed_site: Option<LoopStepMixedSiteRows<B>>,
    pub(crate) channel_delta: Option<LoopStepChannelDeltaRows<B>>,
    pub(crate) latent: Option<LoopStepLatentRows<B>>,
    pub(crate) indexer: Option<LoopStepIndexerRows<B>>,
    pub(crate) dsa: Option<LoopStepDsaRows<B>>,
    pub(crate) moe: Option<super::moe::Scratch<B>>,
    pub(crate) gated: Option<LoopStepGatedRows<B>>,
    pub(crate) ngram: Option<LoopStepNgramRows<B>>,
    pub(crate) ungated_moe: Option<super::moe_ungated::LoopStepUngatedMoeRows<B>>,
}

#[cfg(feature = "native-cuda")]
fn checked_scratch_elems(what: &str, a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_mul(b)
        .ok_or_else(|| EngError::BadRequest(format!("loop step scratch {what} overflows")))
}

#[cfg(feature = "native-cuda")]
fn checked_scratch_add(what: &str, a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_add(b)
        .ok_or_else(|| EngError::BadRequest(format!("loop step scratch {what} overflows")))
}

#[cfg(feature = "native-cuda")]
fn alloc_latent_rows<A: PhasedAlloc>(
    a: &A,
    rows: usize,
    d: LatentScratchSpec,
) -> Result<LoopStepLatentRows<A::Buf>, EngError> {
    use super::attend::latent::{PART_ROWS, UNABSORBED_TILE_KEYS};
    use crate::kernels::cuda::resident::block_ops::MLA_GROUP;

    if d.heads == 0
        || d.head_dim == 0
        || d.key_dim == 0
        || d.rank == 0
        || d.rot_dims == 0
        || d.query_rank == 0
    {
        return Err(EngError::BadRequest(
            "loop_step scratch: latent dims must all be non-zero".to_owned(),
        ));
    }
    let row = checked_scratch_add("latent row", d.rank, d.rot_dims)?;
    let q_row = checked_scratch_add("latent query row", d.key_dim, d.rot_dims)?;
    let width = checked_scratch_elems("latent width", d.heads, d.head_dim)?;
    let kv_tile = checked_scratch_elems(
        "latent kv_tile",
        checked_scratch_elems("latent kv_tile rows", UNABSORBED_TILE_KEYS, width)?,
        2,
    )?;
    let min_absorbed = checked_scratch_elems(
        "latent absorbed bytes",
        checked_scratch_elems("latent absorbed elems", d.heads, row)?,
        size_of::<f32>(),
    )?;
    let min_mixed = checked_scratch_elems(
        "latent mixed bytes",
        checked_scratch_elems("latent mixed elems", d.heads, d.rank)?,
        size_of::<f32>(),
    )?;
    let part_groups = checked_scratch_elems("latent part groups", PART_ROWS, MLA_GROUP)?;
    let part_a = checked_scratch_elems(
        "latent part",
        part_groups,
        checked_scratch_add("latent part cols", d.rank, 4)?,
    )?;
    let part_b = checked_scratch_elems(
        "latent part chunk",
        checked_scratch_elems("latent part rows", rows, d.heads)?,
        2,
    )?;
    let q_elems = checked_scratch_elems(
        "latent query",
        checked_scratch_elems("latent query heads", rows, d.heads)?,
        q_row,
    )?;
    let w_elems = checked_scratch_elems("latent width rows", rows, width)?;
    Ok(LoopStepLatentRows {
        query_low: a.floats(checked_scratch_elems(
            "latent query_low",
            rows,
            d.query_rank,
        )?)?,
        query_low_q8: a.bytes(q8_act_or_gemm_bytes(d.query_rank, rows)?)?,
        query: a.floats(q_elems)?,
        latent: a.floats(checked_scratch_elems("latent rows", rows, row)?)?,
        absorbed: a.bytes(kv_tile.max(min_absorbed))?,
        part: a.floats(part_a.max(part_b))?,
        mixed: a.bytes(kv_tile.max(min_mixed))?,
        attended: a.floats(w_elems)?,
        gate: a.floats(w_elems)?,
        gated: a.floats(w_elems)?,
    })
}

#[cfg(feature = "native-cuda")]
fn q8_act_or_gemm_bytes(width: usize, rows: usize) -> Result<usize, EngError> {
    let q8_bytes = crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes(width, rows)
        .ok_or_else(|| EngError::BadRequest("a q8 rows size overflows".to_owned()))?;
    Ok(
        q8_bytes.max(crate::kernels::cuda::prefill::gemm_q::gemm_q_act_bytes(
            width, rows,
        )?),
    )
}

#[cfg(feature = "native-cuda")]
fn declare_dsa_rows<A: Alloc>(
    a: &A,
    dsa: Option<LoopStepDsaDims>,
    rows: usize,
    hidden: usize,
    kv_width: usize,
) -> Result<Option<LoopStepDsaRows<A::Buf>>, EngError> {
    use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;

    let Some(d) = dsa else {
        return Ok(None);
    };
    if d.dsa_heads == 0 || d.dsa_head_dim == 0 || d.dsa_topk == 0 || d.max_ctx == 0 {
        return Err(EngError::BadRequest(
            "loop_step scratch: dsa dims must all be non-zero".to_owned(),
        ));
    }
    let idx_q_width = checked_scratch_elems("dsa idx_q_width", d.dsa_heads, d.dsa_head_dim)?;
    let q_in_q8_bytes = q8_1_bytes(hidden, rows).ok_or_else(|| {
        EngError::BadRequest("loop_step scratch dsa q_in_q8 overflows".to_owned())
    })?;
    Ok(Some(LoopStepDsaRows {
        k: a.floats(checked_scratch_elems("dsa k", rows, kv_width)?)?,
        v: a.floats(checked_scratch_elems("dsa v", rows, kv_width)?)?,
        q_in_norm: a.floats(checked_scratch_elems("dsa q_in_norm", rows, hidden)?)?,
        q_in_norm_q8: a.bytes(q_in_q8_bytes)?,
        q_idx: a.floats(checked_scratch_elems("dsa q_idx", rows, idx_q_width)?)?,
        w_idx: a.floats(checked_scratch_elems("dsa w_idx", rows, d.dsa_heads)?)?,
        k_raw: a.floats(checked_scratch_elems("dsa k_raw", rows, d.dsa_head_dim)?)?,
        k_idx: a.floats(checked_scratch_elems("dsa k_idx", rows, d.dsa_head_dim)?)?,
        scores: a.floats(d.max_ctx)?,
        selected: a.bytes(checked_scratch_elems(
            "dsa selected",
            d.dsa_topk,
            size_of::<i32>(),
        )?)?,
    }))
}

/// Declares all shared `LoopStep` execution scratch buffers across four (or five with latent)
/// lifetime classes:
/// - Phase `(0, usize::MAX)` persistent: residual ping-pong, norms, branch outputs, `product_q8`,
///   `fixup`, `logits`, `shortlist`, mHC/gated routing buffers (and `mixed_site.head`), and
///   load-time-zeroed MoE buffers (`status`, `gated.1`, `shared` pinned automatically by
///   [`ArenaCount::zeroed`]).
/// - Phase `(1, 1)` mixer (Attention / Gated DeltaNet / QSA): `core.{proj, conv_out, read}`,
///   `attn_out`, `q_out`, `q8a`, `part`, `kv_q8`, `channel_delta`, and `indexer` (`core.read_q8`
///   spans `(1, 2)` for latent steps so Phase-2 latent attention reuses it safely).
/// - Optional Phase `(2, 2)` latent attention for latent specs (shifting FFN/MoE to
///   `(3, 3)` and n-gram PLE to `(4, 4)`, leaving non-latent packing byte-for-byte unchanged).
/// - FFN / MoE: `gu`, `act`, `q8f`, and non-zeroed `moe::Scratch` buffers.
/// - n-gram PLE input rows: `raw`, `rows`, `keys`, `projected`, `gated`, `normed`, and `update`.
///
/// Mixer, FFN/MoE, and n-gram PLE phases run sequentially and never overlap. Even
/// `FIFI_CUDA_AUX_STREAM` overlaps only within-phase shared+routed FFN or Q/K/V work.
/// `prefill_compact_rows` borrows only one post-walk scratch buffer alongside Phase-0 `resid`
/// and `fixup`.
#[cfg(feature = "native-cuda")]
pub(crate) fn declare_loop_step_scratch<A: PhasedAlloc>(
    a: &A,
    s: &LoopStepScratchSpec,
) -> Result<LoopStepScratch<A::Buf>, EngError> {
    use crate::kernels::cuda::prefill::attn_prefill::CPF_ATTN_PART_CAP;
    use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;

    if s.streams == 0 {
        return Err(EngError::BadRequest(
            "loop_step scratch: streams must be at least 1".to_owned(),
        ));
    }
    if s.mixed_site && s.streams != super::site::MIXED {
        return Err(EngError::BadRequest(format!(
            "loop_step scratch: Site::Mixed requires {} streams, got {}",
            super::site::MIXED,
            s.streams
        )));
    }
    if let Some(g) = s.gated {
        if s.mixed_site {
            return Err(EngError::BadRequest(
                "loop_step scratch: Site::Gated cannot be combined with Site::Mixed".to_owned(),
            ));
        }
        if s.streams != g.branches {
            return Err(EngError::BadRequest(format!(
                "loop_step scratch: Site::Gated requires {} streams, got {}",
                g.branches, s.streams
            )));
        }
    }
    if let Some(d) = s.channel_delta
        && (d.time_step_rank == 0 || d.heads == 0 || d.width == 0)
    {
        return Err(EngError::BadRequest(
            "loop_step scratch: channel_delta dims must all be non-zero".to_owned(),
        ));
    }
    if let Some(u) = s.ungated_moe {
        u.validate(s.hidden)?;
    }
    let rows = s.rows;
    let h = s.hidden;
    let router_q8_bytes = q8_1_bytes(2 * h, rows)
        .ok_or_else(|| EngError::BadRequest("a q8 rows size overflows".to_owned()))?;
    let has_latent = s.latent.is_some();
    let read_q8_phase = if has_latent { (1, 2) } else { (1, 1) };
    let ffn_phase = if has_latent { 3 } else { 2 };
    let ngram_phase = if has_latent { 4 } else { 3 };
    let core = Core::new_phased(
        a,
        Widths {
            rows,
            hidden: h,
            streams: s.streams,
            proj: s.proj_width,
            conv: s.conv_width,
            read: s.value_width,
            product: s.ff.max(h).max(s.value_width).max(s.q_width),
            vocab: s.vocab,
            fixup: s.fixup,
        },
        [(0, usize::MAX), (1, 1), read_q8_phase],
    )?;
    let (streams, routed, router_normed, router_q8, router_logits, route_cell, mixed_site, gated) =
        a.in_phase(0, usize::MAX, |a| {
            let mixed_site = s
                .mixed_site
                .then(|| {
                    let s2 = checked_scratch_elems("mixed_site streams^2", s.streams, s.streams)?;
                    Ok::<_, EngError>(LoopStepMixedSiteRows {
                        branch: a.floats(checked_scratch_elems("mixed_site branch", rows, h)?)?,
                        post: a.floats(checked_scratch_elems(
                            "mixed_site post",
                            rows,
                            s.streams,
                        )?)?,
                        comb: a.floats(checked_scratch_elems("mixed_site comb", rows, s2)?)?,
                        head: a.floats(h)?,
                    })
                })
                .transpose()?;
            let gated = s
                .gated
                .map(|g| {
                    let width = checked_scratch_elems("gated width", g.branches, h)?;
                    Ok::<_, EngError>(LoopStepGatedRows {
                        gate: a.floats(checked_scratch_elems("gated gate", rows, g.branches)?)?,
                        normed: a.floats(checked_scratch_elems("gated normed", rows, width)?)?,
                        low: a.floats(checked_scratch_elems("gated low", rows, g.rank)?)?,
                        mix: a.floats(checked_scratch_elems("gated mix", rows, width)?)?,
                    })
                })
                .transpose()?;
            Ok((
                a.floats(rows * 2 * h)?,
                a.floats(rows * h)?,
                a.floats(rows * 2 * h)?,
                a.bytes(router_q8_bytes)?,
                a.floats(rows * 8)?,
                a.floats(rows * 6)?,
                mixed_site,
                gated,
            ))
        })?;
    let (attn_out, q_out, q8a, part, kv_q8, channel_delta, indexer, dsa) =
        a.in_phase(1, 1, |a| {
            let kv_q8 = s
                .q8_kv
                .then(|| {
                    Ok::<_, EngError>((a.floats(rows * s.kv_width)?, a.floats(rows * s.kv_width)?))
                })
                .transpose()?;
            let channel_delta = s
                .channel_delta
                .map(|d| {
                    let w = checked_scratch_elems("channel_delta width", rows, d.width)?;
                    let hd = checked_scratch_elems("channel_delta heads", rows, d.heads)?;
                    let wh = checked_scratch_add("channel_delta width+heads", d.width, d.heads)?;
                    Ok::<_, EngError>(LoopStepChannelDeltaRows {
                        low: a.floats(checked_scratch_elems(
                            "channel_delta low",
                            rows,
                            d.time_step_rank,
                        )?)?,
                        decay_in: a.floats(w)?,
                        decay: a.floats(w)?,
                        gate_in: a.floats(w)?,
                        beta: a.floats(hd)?,
                        delta: a.floats(hd)?,
                        strengths: a.floats(checked_scratch_elems(
                            "channel_delta strengths",
                            rows,
                            wh,
                        )?)?,
                    })
                })
                .transpose()?;
            let indexer = s
                .indexer
                .map(|d| {
                    let score_elems = (rows * d.cap_blocks).max(d.max_cap_blocks);
                    let chosen_elems = (rows * d.budget_blocks).max(d.max_budget_blocks);
                    Ok::<_, EngError>(LoopStepIndexerRows {
                        queries: a.floats(rows * d.heads * d.dim)?,
                        scores: a.floats(score_elems)?,
                        chosen: a.bytes(chosen_elems * 4)?,
                    })
                })
                .transpose()?;
            let dsa = declare_dsa_rows(a, s.dsa, rows, h, s.kv_width)?;
            let (attn_out, q_out, q8a, part) = if s.q_width == 0 {
                (a.floats(0)?, a.floats(0)?, a.bytes(0)?, a.bytes(0)?)
            } else {
                (
                    a.floats(rows * s.q_width)?,
                    a.floats(rows * s.q_width)?,
                    a.bytes(q8_act_or_gemm_bytes(s.q_width, rows)?)?,
                    a.bytes(CPF_ATTN_PART_CAP)?,
                )
            };
            Ok((
                attn_out,
                q_out,
                q8a,
                part,
                kv_q8,
                channel_delta,
                indexer,
                dsa,
            ))
        })?;
    let latent = a.in_phase(2, 2, |a| {
        s.latent.map(|d| alloc_latent_rows(a, rows, d)).transpose()
    })?;
    let ungated_shortcut = a.in_phase(0, ffn_phase, |a| {
        s.ungated_moe
            .filter(|u| u.needs_shortcut)
            .map(|_| a.floats(checked_scratch_elems("ungated shortcut", rows, h)?))
            .transpose()
    })?;
    let (gu, act, q8f, moe, ungated_moe) = a.in_phase(ffn_phase, ffn_phase, |a| {
        let moe = s
            .moe
            .map(|dims| super::moe::Scratch::new(a, dims, rows))
            .transpose()?;
        let ungated_moe = s
            .ungated_moe
            .map(|u| {
                super::moe_ungated::declare_ungated_moe_phase2(a, u, h, rows, ungated_shortcut)
            })
            .transpose()?;
        Ok((
            a.floats(rows * 2 * s.ff)?,
            a.floats(rows * s.ff)?,
            a.bytes(q8_act_or_gemm_bytes(s.ff, rows)?)?,
            moe,
            ungated_moe,
        ))
    })?;
    let ngram = a.in_phase(ngram_phase, ngram_phase, |a| {
        s.ngram
            .map(|ng| {
                let width = checked_scratch_elems("ngram width", ng.branches, h)?;
                let raw_rows = checked_scratch_elems("ngram raw rows", rows, ng.rows_per_token)?;
                Ok::<_, EngError>(LoopStepNgramRows {
                    raw: a.bytes(checked_scratch_elems("ngram raw", raw_rows, ng.row_bytes)?)?,
                    rows: a.floats(checked_scratch_elems("ngram rows", rows, ng.embed)?)?,
                    keys: a.floats(checked_scratch_elems("ngram keys", rows, width)?)?,
                    projected: a.floats(checked_scratch_elems("ngram projected", rows, h)?)?,
                    gated: a.floats(width)?,
                    normed: a.floats(width)?,
                    update: a.floats(checked_scratch_elems("ngram update", rows, width)?)?,
                })
            })
            .transpose()
    })?;
    Ok(LoopStepScratch {
        core,
        streams,
        routed,
        router_normed,
        router_q8,
        router_logits,
        route_cell,
        attn_out,
        gu,
        act,
        q_out,
        q8a,
        q8f,
        part,
        kv_q8,
        mixed_site,
        channel_delta,
        latent,
        indexer,
        dsa,
        moe,
        gated,
        ngram,
        ungated_moe,
    })
}

/// Computes the exact packed `LoopArena` physical byte budget for a shared `LoopStep` scratch spec.
#[cfg(feature = "native-cuda")]
pub(crate) fn plan_loop_step_scratch_bytes(spec: &LoopStepScratchSpec) -> Result<u64, EngError> {
    plan(|a| declare_loop_step_scratch(a, spec))
}

/// Allocates a single lifetime-aliased `LoopArena` slab backing all shared `LoopStep` scratch
/// buffers (rows + optional QSA indexer + optional MoE scratch) and returns `(scratch, plan_bytes)`.
#[cfg(feature = "native-cuda")]
pub(crate) fn open_loop_step_scratch(
    ctx: &CudaContext,
    spec: &LoopStepScratchSpec,
    admission: Option<&VmmAdmission>,
) -> Result<(LoopStepScratch<DeviceBuffer>, u64), EngError> {
    let planned_bytes = plan_loop_step_scratch_bytes(spec)?;
    crate::family::mem::alloc_sampler::sample("loop_step_scratch_before");
    let scratch = alloc_phased!(ctx, admission, |a| declare_loop_step_scratch(a, spec))?;
    crate::family::mem::alloc_sampler::sample_with(
        "loop_step_scratch_after",
        &[("scratch_plan_bytes", planned_bytes as i64)],
    );
    Ok((scratch, planned_bytes))
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests {
    use super::*;
    use crate::kernels::ARENA_ALIGN;

    /// The devices without a kernel-layout authority size the q8_1 product scratch with
    /// [`product_q8_bytes_portable`]; this pins it to the CUDA authority over the shapes both
    /// accept, so the two rules cannot drift apart unnoticed. Every shape here is inside the
    /// authority's domain, so the error branch guards a later grid extension rather than today's
    /// shapes.
    #[test]
    fn the_portable_product_q8_size_matches_the_cuda_authority() {
        for width in [1usize, 64, 255, 256, 257, 1024, 4095, 4096, 32_767, 32_768] {
            for rows in [1usize, 2, 15, 16, 17, 31, 32, 33, 128, 1024, 4096] {
                let k = width
                    .checked_next_multiple_of(256)
                    .expect("a grid width overflows");
                let authority = product_q8_bytes(width, rows);
                let portable = product_q8_bytes_portable(k, rows);
                assert_eq!(
                    authority.is_ok(),
                    portable.is_ok(),
                    "width {width} rows {rows}"
                );
                if let (Ok(authority), Ok(portable)) = (authority, portable) {
                    assert_eq!(authority, portable, "width {width} rows {rows}");
                }
            }
        }
    }

    #[test]
    fn both_product_q8_sizes_refuse_zero_rows() {
        assert!(matches!(
            product_q8_bytes(256, 0),
            Err(crate::EngError::BadRequest(_))
        ));
        assert!(matches!(
            product_q8_bytes_portable(256, 0),
            Err(crate::EngError::BadRequest(_))
        ));
    }

    #[test]
    fn arena_count_aliases_disjoint_phases_and_preserves_overlapping_disjointness() {
        let w = Widths {
            rows: 1024,
            hidden: 2048,
            streams: 4,
            proj: 3 * 2048,
            conv: 3 * 2048,
            read: 2048,
            product: 8192,
            vocab: 131_072,
            fixup: 0,
        };
        let count = ArenaCount::default();
        let _core = Core::new_phased(&count, w, [(0, 3), (1, 1), (1, 2)]).expect("core phased");
        // Phase 1 (Delta-only): 32 MiB; Phase 2 (MLA-only): 48 MiB; Phase 3 (FFN/MoE): 64 MiB.
        count
            .in_phase(1, 1, |a| {
                a.bytes(32 * 1024 * 1024)?;
                Ok(())
            })
            .unwrap();
        count
            .in_phase(2, 2, |a| {
                a.bytes(48 * 1024 * 1024)?;
                Ok(())
            })
            .unwrap();
        count
            .in_phase(3, 3, |a| {
                a.bytes(64 * 1024 * 1024)?;
                // Load-time-zeroed buffer inside narrowed phase (3, 3) must pin to full lifetime
                // `(0, usize::MAX)` so earlier phases never overwrite its zeroed invariant.
                a.zeroed(4)?;
                Ok(())
            })
            .unwrap();

        let plan = count.plan().expect("plan");
        let tensors = count.tensors();
        let zeroed_tensor = tensors.last().expect("zeroed tensor");
        assert_eq!((zeroed_tensor.first, zeroed_tensor.last), (0, usize::MAX));
        let unaliased = count.unaliased_total();
        let packed = plan.total as u64;
        assert!(
            packed + 64 * 1024 * 1024 <= unaliased,
            "disjoint phases should alias at least 64 MiB (unaliased={unaliased}, packed={packed})"
        );

        // Verify alignment and strict byte-range disjointness for every overlapping phase pair.
        for (i, ti) in tensors.iter().enumerate() {
            let oi = plan.offsets[i];
            assert_eq!(oi % ARENA_ALIGN, 0);
            assert!(oi + ti.bytes <= plan.total);
            for (j, tj) in tensors.iter().enumerate().skip(i + 1) {
                if ti.first <= tj.last && tj.first <= ti.last {
                    let oj = plan.offsets[j];
                    let disjoint = oi + ti.bytes <= oj || oj + tj.bytes <= oi;
                    assert!(
                        disjoint,
                        "overlapping phases [{},{}] and [{},{}] collided: [{oi}..{}) vs [{oj}..{})",
                        ti.first,
                        ti.last,
                        tj.first,
                        tj.last,
                        oi + ti.bytes,
                        oj + tj.bytes
                    );
                }
            }
        }
    }

    #[test]
    fn cuda_arena_on_device_materializes_and_validates_plan() {
        if !crate::kernels::cuda::device_present(
            "cuda_arena_on_device_materializes_and_validates_plan",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let count = ArenaCount::default();
        count.in_phase(0, 2, |a| a.bytes(4096)).unwrap();
        count.in_phase(1, 1, |a| a.bytes(8192)).unwrap();
        count.in_phase(2, 2, |a| a.bytes(8192)).unwrap();
        let plan = count.plan().expect("plan");
        assert_eq!(plan.total, 4096 + 8192);

        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain::DiscreteDevice, ResourceLedger,
        };
        let admission = VmmAdmission {
            ledger: std::sync::Arc::new(ResourceLedger::discrete(plan.total as u64, 0)),
            snapshot_covers_experts: false,
        };
        let free = || admission.ledger.domain_headroom(DiscreteDevice);
        let open = || ArenaOnDevice::from_count(&ctx, &count, Some(&admission));
        let arena = open().expect("arena");
        assert_eq!(free(), 0);
        assert!(matches!(open(), Err(EngError::MemoryPlan(_))));
        let p0 = arena.in_phase(0, 2, |a| a.bytes(4096)).expect("p0");
        let p1 = arena.in_phase(1, 1, |a| a.bytes(8192)).expect("p1");
        let p2 = arena.in_phase(2, 2, |a| a.bytes(8192)).expect("p2");
        let backing = arena.finish().expect("finish");
        assert_eq!(backing.buffer.physical_device_bytes(), 4096 + 8192);
        assert_eq!(p0.physical_device_bytes(), 0);
        assert_eq!(p1.physical_device_bytes(), 0);
        assert_eq!(p2.physical_device_bytes(), 0);

        // Phase 1 and Phase 2 share the exact same physical offset (`4096`), distinct from Phase 0.
        assert_eq!(
            p1.range(0, 8192).unwrap().offset(),
            p2.range(0, 8192).unwrap().offset()
        );
        assert_ne!(
            p0.range(0, 4096).unwrap().offset(),
            p1.range(0, 8192).unwrap().offset()
        );

        drop((backing, p0, p1));
        assert_eq!(free(), 0, "last alias still holds the packed charge");
        drop(p2);
        assert_eq!(free(), plan.total as u64);

        // Size mismatch or under-materialization must fail closed.
        let bad = open().expect("arena bad");
        assert!(bad.bytes(1024).is_err());
        assert!(bad.finish().is_err());
        assert_eq!(free(), plan.total as u64);

        // Empty arena plans and zero-byte slots (e.g. cardless fixup = 0) materialize cleanly.
        let empty_count = ArenaCount::default();
        assert_eq!(empty_count.total().unwrap(), 0);
        let empty_arena =
            ArenaOnDevice::from_count(&ctx, &empty_count, Some(&admission)).expect("empty arena");
        let empty_backing = empty_arena.finish().expect("empty finish");
        assert_eq!(empty_backing.buffer.physical_device_bytes(), 0);

        let zero_slot = ArenaCount::default();
        zero_slot.bytes(0).unwrap();
        zero_slot.zeroed(0).unwrap();
        assert_eq!(zero_slot.total().unwrap(), 0);
        let z_arena = ArenaOnDevice::from_count(&ctx, &zero_slot, None).expect("zero slot arena");
        assert_eq!(z_arena.bytes(0).unwrap().bytes(), 0);
        assert_eq!(z_arena.zeroed(0).unwrap().bytes(), 0);
        assert_eq!(z_arena.finish().unwrap().buffer.physical_device_bytes(), 0);
    }

    #[test]
    fn loop_step_scratch_aliases_mixer_and_moe_phases_across_families() {
        let specs = [
            // Flint v1.1 GGUF MoE geometry (rows=1024, h=2048, ff=1536, 128E top-8, gated shared).
            (
                "flint_moe",
                LoopStepScratchSpec {
                    rows: 1024,
                    hidden: 2048,
                    streams: 1,
                    ff: 1536,
                    proj_width: 8192,
                    conv_width: 1,
                    value_width: 1,
                    q_width: 4096,
                    kv_width: 512,
                    vocab: 151_936,
                    fixup: 1_048_576,
                    q8_kv: true,
                    mixed_site: false,
                    channel_delta: None,
                    latent: None,
                    indexer: None,
                    dsa: None,
                    moe: Some(super::super::moe::Dims {
                        hidden: 2048,
                        inner: 768,
                        experts: 128,
                        used: 8,
                        gated_shared: true,
                    }),
                    gated: None,
                    ngram: None,
                    ungated_moe: None,
                },
            ),
            // Qwen4 / Flash-Next sparse-attention MoE geometry with QSA indexer.
            (
                "qwen4_qsa_moe",
                LoopStepScratchSpec {
                    rows: 1024,
                    hidden: 2048,
                    streams: 4,
                    ff: 1024,
                    proj_width: 12_288,
                    conv_width: 8192,
                    value_width: 4096,
                    q_width: 4096,
                    kv_width: 512,
                    vocab: 248_320,
                    fixup: 1_048_576,
                    q8_kv: true,
                    mixed_site: false,
                    channel_delta: None,
                    latent: None,
                    indexer: Some(LoopStepIndexerDims {
                        heads: 4,
                        dim: 128,
                        cap_blocks: 2048,
                        budget_blocks: 128,
                        max_cap_blocks: 2048,
                        max_budget_blocks: 128,
                    }),
                    dsa: None,
                    moe: Some(super::super::moe::Dims {
                        hidden: 2048,
                        inner: 512,
                        experts: 256,
                        used: 8,
                        gated_shared: true,
                    }),
                    gated: Some(LoopStepGatedDims {
                        branches: 4,
                        rank: 64,
                    }),
                    ngram: Some(LoopStepNgramDims {
                        branches: 4,
                        embed: 320,
                        rows_per_token: 2,
                        row_bytes: 90,
                    }),
                    ungated_moe: None,
                },
            ),
            // Dense hybrid LoopStep geometry (SenseNova).
            (
                "sensenova_dense",
                LoopStepScratchSpec {
                    rows: 1024,
                    hidden: 2048,
                    streams: 1,
                    ff: 6144,
                    proj_width: 12_288,
                    conv_width: 8192,
                    value_width: 4096,
                    q_width: 4096,
                    kv_width: 512,
                    vocab: 151_936,
                    fixup: 1_048_576,
                    q8_kv: true,
                    mixed_site: false,
                    channel_delta: None,
                    latent: None,
                    indexer: None,
                    dsa: None,
                    moe: None,
                    gated: None,
                    ngram: None,
                    ungated_moe: None,
                },
            ),
        ];

        for (label, spec) in specs {
            let count = ArenaCount::default();
            let _ = declare_loop_step_scratch(&count, &spec).expect(label);
            let plan = count.plan().expect("plan");
            let tensors = count.tensors();
            let unaliased = count.unaliased_total();
            let packed = plan.total as u64;
            assert_eq!(
                packed,
                plan_loop_step_scratch_bytes(&spec).expect("plan bytes"),
                "{label}: plan_loop_step_scratch_bytes mismatch"
            );
            assert!(
                packed + 64 * 1024 * 1024 <= unaliased,
                "{label}: expected >= 64 MiB aliasing savings (unaliased={unaliased}, packed={packed})"
            );
            // Verify strict alignment and non-overlap for every pair of overlapping phases.
            for (i, ti) in tensors.iter().enumerate() {
                let oi = plan.offsets[i];
                assert_eq!(oi % ARENA_ALIGN, 0, "{label}: tensor {i} unaligned");
                assert!(oi + ti.bytes <= plan.total, "{label}: tensor {i} OOB");
                for (j, tj) in tensors.iter().enumerate().skip(i + 1) {
                    if ti.first <= tj.last && tj.first <= ti.last {
                        let oj = plan.offsets[j];
                        assert!(
                            oi + ti.bytes <= oj || oj + tj.bytes <= oi,
                            "{label}: phase overlap collision between [{},{}] and [{},{}]",
                            ti.first,
                            ti.last,
                            tj.first,
                            tj.last
                        );
                    }
                }
            }
        }

        // Widths not divisible by MATRIX_ROW_PADDING (512) need more q8_1 bytes than gemm_q
        // bytes; pin both q8a (phase 1) and q8f (phase 2) to >= q8_1_bytes(width, rows).
        for (rows, width, expected) in [(8usize, 256usize, 4608usize), (32, 768, 36_864)] {
            assert_eq!(q8_act_or_gemm_bytes(width, rows).unwrap(), expected);
            let spec = LoopStepScratchSpec {
                rows,
                hidden: width,
                streams: 1,
                ff: width,
                proj_width: width,
                conv_width: width,
                value_width: width,
                q_width: width,
                kv_width: width,
                vocab: 64,
                fixup: 0,
                q8_kv: false,
                mixed_site: false,
                channel_delta: None,
                latent: None,
                indexer: None,
                dsa: None,
                moe: None,
                gated: None,
                ngram: None,
                ungated_moe: None,
            };
            let count = ArenaCount::default();
            let _ = declare_loop_step_scratch(&count, &spec).expect("non-512 q8 scratch");
            let p1_q8 = count
                .tensors()
                .iter()
                .filter(|t| t.first == 1 && t.last == 1 && t.bytes == expected)
                .count();
            let p2_q8 = count
                .tensors()
                .iter()
                .filter(|t| t.first == 2 && t.last == 2 && t.bytes == expected)
                .count();
            assert_eq!(
                p1_q8, 2,
                "rows={rows} width={width}: expected read_q8 and q8a == {expected} bytes"
            );
            assert_eq!(
                p2_q8, 1,
                "rows={rows} width={width}: expected q8f == {expected} bytes"
            );
        }
    }

    #[test]
    fn cuda_open_loop_step_scratch_materializes_single_aliased_backing() {
        if !crate::kernels::cuda::device_present(
            "cuda_open_loop_step_scratch_materializes_single_aliased_backing",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let spec = LoopStepScratchSpec {
            rows: 64,
            hidden: 2048,
            streams: 1,
            ff: 1024,
            proj_width: 8192,
            conv_width: 4096,
            value_width: 2048,
            q_width: 4096,
            kv_width: 512,
            vocab: 32_768,
            fixup: 262_144,
            q8_kv: true,
            mixed_site: false,
            channel_delta: None,
            latent: None,
            indexer: Some(LoopStepIndexerDims {
                heads: 4,
                dim: 128,
                cap_blocks: 256,
                budget_blocks: 64,
                max_cap_blocks: 256,
                max_budget_blocks: 64,
            }),
            dsa: None,
            moe: Some(super::super::moe::Dims {
                hidden: 2048,
                inner: 512,
                experts: 64,
                used: 8,
                gated_shared: true,
            }),
            gated: None,
            ngram: None,
            ungated_moe: None,
        };
        let live_before = ctx.live_bytes();
        let (sc, planned) =
            open_loop_step_scratch(&ctx, &spec, None).expect("open loop step scratch");
        let live_after = ctx.live_bytes();
        assert!(planned > 0);
        // Single LoopArena backing: exact planned allocation with zero physical double-counting.
        assert_eq!((live_after - live_before) as u64, planned);
        assert_eq!(sc.core.resid[0].physical_device_bytes(), 0);
        assert_eq!(sc.core.fixup.physical_device_bytes(), 0);
        assert_eq!(sc.part.physical_device_bytes(), 0);
        assert_eq!(sc.gu.physical_device_bytes(), 0);
        let moe = sc.moe.as_ref().expect("moe scratch");
        assert_eq!(moe.status.physical_device_bytes(), 0);
        assert_eq!(moe.gate_up.physical_device_bytes(), 0);
        // Phase-0 `fixup` and `resid` never overlap Phase-1 `part` or Phase-2 `gu`.
        let fix_off = sc.core.fixup.range(0, 4).unwrap().offset();
        let part_off = sc.part.range(0, 4).unwrap().offset();
        let gu_off = sc.gu.range(0, 4).unwrap().offset();
        assert_ne!(fix_off, part_off);
        assert_ne!(fix_off, gu_off);
    }

    #[test]
    fn loop_step_scratch_mixed_site_and_channel_delta_plans_deterministically() {
        let base = LoopStepScratchSpec {
            rows: 64,
            hidden: 256,
            streams: 1,
            ff: 512,
            proj_width: 512,
            conv_width: 512,
            value_width: 256,
            q_width: 256,
            kv_width: 128,
            vocab: 4096,
            fixup: 65_536,
            q8_kv: false,
            mixed_site: false,
            channel_delta: None,
            latent: None,
            indexer: None,
            dsa: None,
            moe: None,
            gated: None,
            ngram: None,
            ungated_moe: None,
        };
        let mixed = LoopStepScratchSpec {
            streams: super::super::site::MIXED,
            mixed_site: true,
            ..base
        };
        let both = LoopStepScratchSpec {
            channel_delta: Some(ChannelDeltaScratchSpec {
                time_step_rank: 16,
                heads: 4,
                width: 256,
            }),
            ..mixed
        };
        let with_dsa = LoopStepScratchSpec {
            dsa: Some(LoopStepDsaDims {
                dsa_heads: 4,
                dsa_head_dim: 32,
                dsa_topk: 16,
                max_ctx: 128,
            }),
            ..base
        };
        let b0 = plan_loop_step_scratch_bytes(&base).expect("base plan");
        let b1 = plan_loop_step_scratch_bytes(&mixed).expect("mixed plan");
        let b2 = plan_loop_step_scratch_bytes(&both).expect("mixed+channel plan");
        let b_dsa = plan_loop_step_scratch_bytes(&with_dsa).expect("dsa plan");
        assert!(b1 > b0, "mixed 4-stream scratch must grow ({b1} <= {b0})");
        assert!(b2 > b1, "channel_delta scratch must grow ({b2} <= {b1})");
        assert!(b_dsa > b0, "dsa scratch must grow ({b_dsa} <= {b0})");
        assert_eq!(b2, plan_loop_step_scratch_bytes(&both).expect("repeat"));
        assert_eq!(
            b_dsa,
            plan_loop_step_scratch_bytes(&with_dsa).expect("repeat dsa")
        );
    }

    #[test]
    fn loop_step_scratch_rejects_invalid_stream_mixed_and_channel_specs() {
        let base = LoopStepScratchSpec {
            rows: 16,
            hidden: 128,
            streams: 1,
            ff: 256,
            proj_width: 256,
            conv_width: 128,
            value_width: 128,
            q_width: 128,
            kv_width: 64,
            vocab: 1024,
            fixup: 4096,
            q8_kv: false,
            mixed_site: false,
            channel_delta: None,
            latent: None,
            indexer: None,
            dsa: None,
            moe: None,
            gated: None,
            ngram: None,
            ungated_moe: None,
        };
        let bad = [
            LoopStepScratchSpec { streams: 0, ..base },
            LoopStepScratchSpec {
                streams: 2,
                mixed_site: true,
                ..base
            },
            LoopStepScratchSpec {
                streams: 4,
                mixed_site: true,
                gated: Some(LoopStepGatedDims {
                    branches: 4,
                    rank: 16,
                }),
                ..base
            },
            LoopStepScratchSpec {
                streams: 2,
                gated: Some(LoopStepGatedDims {
                    branches: 4,
                    rank: 16,
                }),
                ..base
            },
            LoopStepScratchSpec {
                channel_delta: Some(ChannelDeltaScratchSpec {
                    time_step_rank: 0,
                    heads: 4,
                    width: 128,
                }),
                ..base
            },
            LoopStepScratchSpec {
                channel_delta: Some(ChannelDeltaScratchSpec {
                    time_step_rank: 8,
                    heads: 0,
                    width: 128,
                }),
                ..base
            },
            LoopStepScratchSpec {
                channel_delta: Some(ChannelDeltaScratchSpec {
                    time_step_rank: 8,
                    heads: 4,
                    width: 0,
                }),
                ..base
            },
            LoopStepScratchSpec {
                dsa: Some(LoopStepDsaDims {
                    dsa_heads: 0,
                    dsa_head_dim: 32,
                    dsa_topk: 4,
                    max_ctx: 16,
                }),
                ..base
            },
            LoopStepScratchSpec {
                latent: Some(LatentScratchSpec {
                    heads: 0,
                    head_dim: 128,
                    key_dim: 128,
                    rank: 512,
                    rot_dims: 64,
                    query_rank: 128,
                }),
                ..base
            },
            LoopStepScratchSpec {
                dsa: Some(LoopStepDsaDims {
                    dsa_heads: 4,
                    dsa_head_dim: 0,
                    dsa_topk: 4,
                    max_ctx: 16,
                }),
                ..base
            },
            LoopStepScratchSpec {
                dsa: Some(LoopStepDsaDims {
                    dsa_heads: 4,
                    dsa_head_dim: 32,
                    dsa_topk: 0,
                    max_ctx: 16,
                }),
                ..base
            },
            LoopStepScratchSpec {
                dsa: Some(LoopStepDsaDims {
                    dsa_heads: 4,
                    dsa_head_dim: 32,
                    dsa_topk: 4,
                    max_ctx: 0,
                }),
                ..base
            },
            LoopStepScratchSpec {
                rows: usize::MAX / 2,
                streams: 4,
                mixed_site: true,
                ..base
            },
        ];
        for spec in bad {
            assert!(
                matches!(
                    plan_loop_step_scratch_bytes(&spec),
                    Err(EngError::BadRequest(_))
                ),
                "expected BadRequest for invalid spec"
            );
        }
    }

    #[test]
    fn loop_step_scratch_latent_aliases_channel_delta_and_moe_phases() {
        let lat = LatentScratchSpec {
            heads: 16,
            head_dim: 128,
            key_dim: 128,
            rank: 512,
            rot_dims: 64,
            query_rank: 256,
        };
        let spec = LoopStepScratchSpec {
            rows: 64,
            hidden: 256,
            streams: super::super::site::MIXED,
            ff: 512,
            proj_width: 768,
            conv_width: 768,
            value_width: 2048,
            q_width: 0,
            kv_width: 576,
            vocab: 4096,
            fixup: 65_536,
            q8_kv: false,
            mixed_site: true,
            channel_delta: Some(ChannelDeltaScratchSpec {
                time_step_rank: 16,
                heads: 4,
                width: 256,
            }),
            latent: Some(lat),
            indexer: None,
            dsa: None,
            moe: Some(super::super::moe::Dims {
                hidden: 256,
                inner: 256,
                experts: 32,
                used: 4,
                gated_shared: false,
            }),
            gated: None,
            ngram: None,
            ungated_moe: None,
        };
        let count = ArenaCount::default();
        let _ = declare_loop_step_scratch(&count, &spec).expect("latent+mixed+moe");
        let plan = count.plan().expect("plan");
        let packed = plan.total as u64;
        let unaliased = count.unaliased_total();
        assert!(
            packed < unaliased,
            "expected latent phase aliasing savings (packed={packed}, unaliased={unaliased})"
        );
        assert_eq!(packed, plan_loop_step_scratch_bytes(&spec).unwrap());
        assert_eq!(
            count
                .entries
                .borrow()
                .iter()
                .filter(|e| e.is_none())
                .count(),
            4,
            "expected attn_out, q_out, q8a, and part to be 0-byte slots when q_width == 0"
        );
        let with_std_q = LoopStepScratchSpec {
            q_width: 256,
            ..spec
        };
        assert!(
            plan_loop_step_scratch_bytes(&with_std_q).expect("std q_width plan") > packed,
            "q_width == 0 should omit standard-attention scratch"
        );

        // 64-head MLA exceeds gemm_q's 32,768 K cap if q_width is populated (64 * 576 = 36,864);
        // latent-only specs keep q_width == 0 and plan cleanly.
        let wide_lat = LoopStepScratchSpec {
            q_width: 0,
            value_width: 64 * 128,
            latent: Some(LatentScratchSpec {
                heads: 64,
                head_dim: 128,
                key_dim: 128,
                rank: 512,
                rot_dims: 64,
                query_rank: 576,
            }),
            ..spec
        };
        assert!(plan_loop_step_scratch_bytes(&wide_lat).expect("64-head latent plan") > packed);
    }

    #[test]
    fn loop_step_scratch_ungated_moe_shortcut_survives_mixer_phase() {
        let spec = LoopStepScratchSpec {
            rows: 16,
            hidden: 128,
            streams: 3,
            ff: 256,
            proj_width: 256,
            conv_width: 128,
            value_width: 128,
            q_width: 128,
            kv_width: 64,
            vocab: 1024,
            fixup: 4096,
            q8_kv: false,
            mixed_site: false,
            channel_delta: None,
            latent: None,
            indexer: None,
            dsa: None,
            moe: None,
            gated: None,
            ngram: None,
            ungated_moe: Some(super::super::moe_ungated::LoopStepUngatedMoeDims {
                latent: Some(64),
                experts: 16,
                top_k: 4,
                shared_ff: 128,
                expert_inter: 128,
                needs_shortcut: true,
            }),
        };
        let count = ArenaCount::default();
        let _ = declare_loop_step_scratch(&count, &spec).expect("ungated moe scratch");
        let p02 = count
            .tensors()
            .iter()
            .filter(|t| t.first == 0 && t.last == 2 && t.bytes == 16 * 128 * 4)
            .count();
        assert_eq!(p02, 1, "shortcut must live across phases 0..=2");
        let p2 = count
            .tensors()
            .iter()
            .filter(|t| t.first == 2 && t.last == 2)
            .count();
        assert!(p2 >= 16, "expected phase-2 ungated MoE buffers, got {p2}");
    }
}
