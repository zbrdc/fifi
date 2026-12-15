//! Where the scratch of a step comes from.
//!
//! A model declares its scratch once, as a function of an [`Alloc`]. Run with [`OnDevice`] (CUDA)
//! or [`OnMetal`] (Metal) the declaration allocates the buffers; run with [`Count`] it only adds
//! up their bytes, so the memory plan of a load cannot drift from what the load then allocates.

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
use crate::kernels::cuda::{
    ArenaPlan, ArenaTensor, CudaContext, DeviceBuffer, DeviceStream, plan_arena,
};
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::kernels::metal::{DeviceBuffer as MetalBuffer, MetalContext};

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
}

pub(crate) trait Alloc {
    type Buf;

    /// `bytes` bytes whose content the step writes before it reads.
    fn bytes(&self, bytes: usize) -> Result<Self::Buf, EngError>;

    /// `bytes` zero bytes.
    fn zeroed(&self, bytes: usize) -> Result<Self::Buf, EngError>;

    /// `count` f32 values.
    fn floats(&self, count: usize) -> Result<Self::Buf, EngError> {
        self.bytes(count * size_of::<f32>())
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

    fn phase_floats(&self, phase: (usize, usize), count: usize) -> Result<Self::Buf, EngError> {
        self.in_phase(phase.0, phase.1, |a| a.floats(count))
    }

    fn phase_q8(
        &self,
        phase: (usize, usize),
        width: usize,
        rows: usize,
    ) -> Result<Self::Buf, EngError> {
        self.in_phase(phase.0, phase.1, |a| a.q8(width, rows))
    }

    fn phase_bytes(&self, phase: (usize, usize), bytes: usize) -> Result<Self::Buf, EngError> {
        self.in_phase(phase.0, phase.1, |a| a.bytes(bytes))
    }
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
    ($ctx:expr, |$a:ident| $body:expr) => {{
        (|| -> Result<_, $crate::EngError> {
            let __count = $crate::family::step::scratch::ArenaCount::default();
            {
                let $a = &__count;
                let _ = ($body)?;
            }
            let __arena = $crate::family::step::scratch::ArenaOnDevice::from_count($ctx, &__count)?;
            let __built = {
                let $a = &__arena;
                ($body)?
            };
            let _ = __arena.finish()?;
            Ok(__built)
        })()
    }};
}
#[cfg(feature = "native-cuda")]
pub(crate) use alloc_phased;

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
    backing: Rc<DeviceBuffer>,
    slots: Vec<Option<(usize, usize)>>,
    cursor: Cell<usize>,
}

#[cfg(feature = "native-cuda")]
impl<'a> ArenaOnDevice<'a> {
    pub(crate) fn from_count(ctx: &'a CudaContext, count: &ArenaCount) -> Result<Self, EngError> {
        let entries = count.entries.borrow();
        let non_zero: Vec<ArenaTensor> = entries.iter().flatten().copied().collect();
        let plan = plan_arena(&non_zero)?;
        let backing = if plan.total == 0 {
            Rc::new(ctx.empty_buffer()?)
        } else {
            Rc::new(ctx.allocate(plan.total)?)
        };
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
    pub(crate) fn finish(self) -> Result<Rc<DeviceBuffer>, EngError> {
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
        self.0.upload(&vec![0u8; bytes])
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

/// The rows every step works in: the residual pair, the normed input of a branch, the rows of a
/// mixer, the scratch of the batched product, the logits row and the shortlist scratch.
pub(crate) struct Core<B = DefaultBuffer> {
    pub(crate) resid: [B; 2],
    /// Which plane of the pair holds the residual.
    pub(crate) cur: Cell<usize>,
    /// True when a plain forward branch in `forward_out` is deferred to fold into the next layer's
    /// mixer RMSNorm (`add_rmsnorm`), skipping a standalone `row_add_kernel` launch.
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
}

impl<B> Core<B> {
    pub(crate) fn new<A: Alloc<Buf = B>>(a: &A, w: Widths) -> Result<Self, EngError> {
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
        })
    }

    /// Like [`Self::new`], tagging persistent core buffers with `phases[0]`, mixer-only buffers
    /// (`proj`, `conv_out`, `read`) with `phases[1]`, and `read_q8` with `phases[2]` so disjoint
    /// execution phases can alias inside a shared [`ArenaOnDevice`].
    #[cfg(feature = "native-cuda")]
    pub(crate) fn new_phased<A: PhasedAlloc<Buf = B>>(
        a: &A,
        w: Widths,
        [persistent, mixer, read_q8_phase]: [(usize, usize); 3],
    ) -> Result<Self, EngError> {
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
        let (proj, conv_out, read) = a.in_phase(mixer.0, mixer.1, |a| {
            Ok((
                a.floats(n * w.proj)?,
                a.floats(n * w.conv)?,
                a.floats(n * w.read)?,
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
    /// Device buffers for logits readback and host-equal shortlist sampling.
    pub(crate) fn shortlist_io<'a>(
        &'a self,
        ctx: &'a CudaContext,
        stream: &'a DeviceStream,
        vocab: usize,
    ) -> ShortlistIo<'a> {
        ShortlistIo {
            ctx,
            stream,
            logits: &self.logits,
            scratch: &self.shortlist,
            vocab,
        }
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests {
    use super::*;
    use crate::kernels::ARENA_ALIGN;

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

        let arena = ArenaOnDevice::from_count(&ctx, &count).expect("arena");
        let p0 = arena.in_phase(0, 2, |a| a.bytes(4096)).expect("p0");
        let p1 = arena.in_phase(1, 1, |a| a.bytes(8192)).expect("p1");
        let p2 = arena.in_phase(2, 2, |a| a.bytes(8192)).expect("p2");
        let backing = arena.finish().expect("finish");
        assert_eq!(backing.physical_device_bytes(), 4096 + 8192);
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

        // Size mismatch or under-materialization must fail closed.
        let bad = ArenaOnDevice::from_count(&ctx, &count).expect("arena bad");
        assert!(bad.bytes(1024).is_err());
        assert!(bad.finish().is_err());

        // Empty arena plans and zero-byte slots (e.g. cardless fixup = 0) materialize cleanly.
        let empty_count = ArenaCount::default();
        assert_eq!(empty_count.total().unwrap(), 0);
        let empty_arena = ArenaOnDevice::from_count(&ctx, &empty_count).expect("empty arena");
        let empty_backing = empty_arena.finish().expect("empty finish");
        assert_eq!(empty_backing.physical_device_bytes(), 0);

        let zero_slot = ArenaCount::default();
        zero_slot.bytes(0).unwrap();
        zero_slot.zeroed(0).unwrap();
        assert_eq!(zero_slot.total().unwrap(), 0);
        let z_arena = ArenaOnDevice::from_count(&ctx, &zero_slot).expect("zero slot arena");
        assert_eq!(z_arena.bytes(0).unwrap().bytes(), 0);
        assert_eq!(z_arena.zeroed(0).unwrap().bytes(), 0);
        assert_eq!(z_arena.finish().unwrap().physical_device_bytes(), 0);
    }
}
