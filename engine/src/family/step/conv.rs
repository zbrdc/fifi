//! The short convolution of a step. It convolves each channel of a row causally with its last
//! `taps - 1` inputs. A ring keeps those inputs on the device between steps.
//!
//! The ring and the row entry are shared. A convolution's [`Variant`] selects what it computes. A
//! ring states the storage order of its rows ([`Order`]). Thus a variant that reads its past oldest
//! first can share the ring's shape and health word with a variant that reads newest first.

use super::rows::{DefaultDevice, Device};
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::relative_prep::OutputConvShape;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};

/// From this many rows a thread of [`Variant::Silu`] walks this many rows of its channel.
pub(crate) const SILU_ROWS_PER_THREAD: usize = 16;

/// Kernel width of [`Variant::Silu`]: three past inputs in the ring plus the current row.
const SILU_TAPS: usize = 4;

/// The order a ring's rows are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// Row 0 is the newest past input. A step shifts the rows down and writes its input at row 0.
    NewestFirst,
    /// Row 0 is the oldest past input. A step shifts the rows up and writes its input at row
    /// `taps - 2`.
    OldestFirst,
}

/// The arithmetic of a convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Variant {
    /// No activation and a residual: `(acc + x) * (1 / sqrt(taps + 1))`, the reciprocal of a
    /// rounded square root. `acc` starts at 0 and adds each lag's product from the current input
    /// back to the oldest. Every operation rounds to nearest even. Reads a
    /// [`Order::NewestFirst`] ring.
    Residual,
    /// Depthwise causal 4-tap convolution followed by SiLU over the first `width` columns of
    /// strided rows, tap 0 multiplying the oldest past input. Reads and advances an
    /// [`Order::OldestFirst`] ring in place.
    Silu,
}

impl Variant {
    /// The ring row order this convolution reads and writes.
    pub(crate) fn order(self) -> Order {
        match self {
            Self::Residual => Order::NewestFirst,
            Self::Silu => Order::OldestFirst,
        }
    }
}

fn check_order(variant: Variant, order: Order) -> Result<(), EngError> {
    if order != variant.order() {
        return Err(EngError::BadRequest(format!(
            "a {variant:?} convolution reads a {:?} ring, not a {order:?} one",
            variant.order()
        )));
    }
    Ok(())
}

fn check_silu_taps(taps: usize) -> Result<(), EngError> {
    if taps != SILU_TAPS {
        return Err(EngError::BadRequest(format!(
            "a Silu convolution takes {SILU_TAPS} taps, got {taps}"
        )));
    }
    Ok(())
}

pub(crate) fn silu_uses_rows_kernel(rows: usize) -> bool {
    rows >= SILU_ROWS_PER_THREAD
}

/// The past inputs of one convolution: `taps - 1` rows of `width` floats in `order`.
pub(crate) struct Ring<'a, D: Device = DefaultDevice> {
    pub(crate) history: D::Range<'a>,
    pub(crate) width: usize,
    pub(crate) taps: usize,
    pub(crate) order: Order,
}

impl<D: Device> Clone for Ring<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Ring<'_, D> {}

impl<'a, D: Device> Ring<'a, D> {
    /// A ring of `taps - 1` rows of `width` floats, the newest first.
    pub(crate) fn newest_first(history: D::Range<'a>, width: usize, taps: usize) -> Self {
        Self {
            history,
            width,
            taps,
            order: Order::NewestFirst,
        }
    }

    /// A ring of `taps - 1` rows of `width` floats, the oldest first.
    pub(crate) fn oldest_first(history: D::Range<'a>, width: usize, taps: usize) -> Self {
        Self {
            history,
            width,
            taps,
            order: Order::OldestFirst,
        }
    }
}

/// The rows of one convolved row hold the input and the taps (`width * taps` floats). Tap `t` of
/// channel `c` sits at `c * taps + t`. These rows also hold the output (exactly the input,
/// or apart from it). Another row field receives the added output in the same kernel call. A value
/// that is not finite marks the health word field.
pub(crate) struct Row<'a, D: Device = DefaultDevice> {
    pub(crate) input: D::Range<'a>,
    pub(crate) taps: D::Range<'a>,
    pub(crate) out: D::Range<'a>,
    pub(crate) add: Option<D::Range<'a>>,
    pub(crate) health: D::Range<'a>,
}

/// Convolves one row with `ring`'s past under `variant`, and moves the row into the ring, on
/// [`DefaultDevice`].
pub(crate) fn row(
    ctx: &<DefaultDevice as Device>::Context,
    stream: &<DefaultDevice as Device>::Stream,
    variant: Variant,
    ring: Ring<'_, DefaultDevice>,
    row: Row<'_, DefaultDevice>,
) -> Result<(), EngError> {
    row_on::<DefaultDevice>(ctx, stream, variant, ring, row)
}

/// Convolves one row with `ring`'s past under `variant`, and moves the row into the ring, on
/// device `D`.
pub(crate) fn row_on<D: Device>(
    ctx: &D::Context,
    stream: &D::Stream,
    variant: Variant,
    ring: Ring<'_, D>,
    row: Row<'_, D>,
) -> Result<(), EngError> {
    check_order(variant, ring.order)?;
    match variant {
        Variant::Residual => D::short_conv_row(
            ctx,
            stream,
            row.input,
            row.taps,
            ring.history,
            row.out,
            row.add,
            row.health,
            ring.width,
            ring.taps,
        ),
        Variant::Silu => Err(EngError::BadRequest(
            "a Silu convolution runs through strided_rows, not row".into(),
        )),
    }
}

/// The planes of a convolved chunk hold `shape.rows` contiguous input rows and the `(taps - 1)`
/// right-aligned oldest-first history rows before row 0. These planes also hold the channel-major
/// taps, the `shape.rows` output rows, and the per-row status words. A value that is not finite
/// marks those status words.
#[cfg(feature = "native-cuda")]
pub(crate) struct Rows<'a> {
    pub(crate) input: DeviceRange<'a>,
    pub(crate) history: DeviceRange<'a>,
    pub(crate) taps: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

#[cfg(feature = "native-cuda")]
impl<'a> Rows<'a> {
    pub(crate) fn from_planes([input, history, taps, out, status]: [DeviceRange<'a>; 5]) -> Self {
        Self {
            input,
            history,
            taps,
            out,
            status,
        }
    }
}

/// Convolves a chunk of rows under `variant`, leaving `rows.input` untouched so the caller can
/// seed the next chunk or decode ring from its tail.
#[cfg(feature = "native-cuda")]
pub(crate) fn rows(
    ctx: &CudaContext,
    stream: &DeviceStream,
    variant: Variant,
    shape: OutputConvShape,
    rows: Rows<'_>,
) -> Result<(), EngError> {
    match variant {
        Variant::Residual => ctx.short_conv_rows(
            stream,
            [rows.input, rows.history, rows.taps, rows.out, rows.status],
            shape,
        ),
        Variant::Silu => Err(EngError::BadRequest(
            "a Silu convolution runs through strided_rows, not rows".into(),
        )),
    }
}

/// The planes of a strided causal convolution hold `rows` input rows spaced `ld` floats apart.
/// The operation convolves the first `ring.width` columns of each input row. These planes also
/// hold the channel-major taps (`width * taps` floats) and `rows` packed output rows
/// (`rows * width` floats).
pub(crate) struct StridedRows<'i, 't, 'o, D: Device = DefaultDevice> {
    pub(crate) input: D::Range<'i>,
    pub(crate) taps: D::Range<'t>,
    pub(crate) out: D::Range<'o>,
    pub(crate) rows: usize,
    pub(crate) ld: usize,
}

/// Convolves `rows.rows` strided rows with `ring`'s past under `variant`, advancing `ring` in
/// place, on device `D`.
pub(crate) fn strided_rows<D: Device>(
    ctx: &D::Context,
    stream: &D::Stream,
    variant: Variant,
    ring: Ring<'_, D>,
    rows: StridedRows<'_, '_, '_, D>,
) -> Result<(), EngError> {
    check_order(variant, ring.order)?;
    match variant {
        Variant::Silu => {
            check_silu_taps(ring.taps)?;
            D::gdn_conv_strided(
                ctx,
                stream,
                rows.rows,
                ring.width,
                rows.ld,
                rows.input,
                rows.taps,
                ring.history,
                rows.out,
            )
        }
        Variant::Residual => Err(EngError::BadRequest(
            "a Residual convolution runs through row or rows, not strided_rows".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_pin_their_ring_order() {
        assert_eq!(Variant::Residual.order(), Order::NewestFirst);
        assert_eq!(Variant::Silu.order(), Order::OldestFirst);
        assert!(check_order(Variant::Residual, Order::NewestFirst).is_ok());
        assert!(check_order(Variant::Silu, Order::OldestFirst).is_ok());
    }

    #[test]
    fn mismatched_ring_order_is_refused() {
        let err = check_order(Variant::Residual, Order::OldestFirst).unwrap_err();
        assert!(
            matches!(err, EngError::BadRequest(ref msg) if msg.contains("NewestFirst") && msg.contains("OldestFirst")),
            "unexpected error: {err:?}"
        );
        let err = check_order(Variant::Silu, Order::NewestFirst).unwrap_err();
        assert!(
            matches!(err, EngError::BadRequest(ref msg) if msg.contains("OldestFirst") && msg.contains("NewestFirst")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn silu_contract_requires_four_taps_and_switches_at_sixteen_rows() {
        assert!(check_silu_taps(4).is_ok());
        assert!(matches!(check_silu_taps(3), Err(EngError::BadRequest(_))));
        assert!(matches!(check_silu_taps(5), Err(EngError::BadRequest(_))));
        assert!(!silu_uses_rows_kernel(1));
        assert!(!silu_uses_rows_kernel(15));
        assert!(silu_uses_rows_kernel(16));
        assert!(silu_uses_rows_kernel(512));
    }
}
