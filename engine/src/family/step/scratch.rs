//! Where the scratch of a step comes from.
//!
//! A model declares its scratch once, as a function of an [`Alloc`]. Run with [`OnDevice`] (CUDA)
//! or [`OnMetal`] (Metal) the declaration allocates the buffers; run with [`Count`] it only adds
//! up their bytes, so the memory plan of a load cannot drift from what the load then allocates.

use std::cell::Cell;

use super::delta::DeltaRows;
use super::rows::{DefaultBuffer, DefaultDevice, Rows, q8};
#[cfg(feature = "native-cuda")]
use super::stepper::ShortlistIo;
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream};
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
