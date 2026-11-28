//! What a step carries from one token to the next.
//!
//! A delta-rule visit keeps a convolution ring and a record, an attention visit a plane of keys
//! and one of values. Each visit of a kind owns a slot. A new sequence starts from zeros.

#[cfg(feature = "native-cuda")]
use super::attend::Cache;
#[cfg(feature = "native-cuda")]
use super::delta::{Delta, DeltaState};
pub(crate) use super::layout::Slots;
use super::layout::StepStateLayout;
use super::rows::{DefaultBuffer, DefaultDevice, Device};
use super::scratch::Alloc;
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::DeviceBuffer;

pub(crate) struct State<B = DefaultBuffer> {
    slots: Slots,
    ring: Option<B>,
    record: Option<B>,
    keys: Vec<B>,
    values: Vec<B>,
}

impl<B> State<B> {
    /// The zeroed state of `slots`.
    pub(crate) fn new<A: Alloc<Buf = B>>(a: &A, slots: Slots) -> Result<Self, EngError> {
        let delta = |floats: usize| -> Result<Option<B>, EngError> {
            if slots.delta == 0 {
                return Ok(None);
            }
            a.zeroed(slots.delta * floats * 4).map(Some)
        };
        let planes = || -> Result<Vec<B>, EngError> {
            (0..slots.attend).map(|_| a.zeroed(slots.plane)).collect()
        };
        Ok(Self {
            slots,
            ring: delta(slots.ring)?,
            record: delta(slots.record)?,
            keys: planes()?,
            values: planes()?,
        })
    }

    /// Allocates the zeroed state described by a validated [`StepStateLayout`].
    /// Verifies layout invariants before allocating so planners and state buffers cannot drift.
    #[allow(
        dead_code,
        reason = "shared layout constructor for families adopting StepStateLayout"
    )]
    pub(crate) fn from_layout<A: Alloc<Buf = B>>(
        a: &A,
        layout: &StepStateLayout,
    ) -> Result<Self, EngError> {
        layout.verify_layout()?;
        Self::new(a, layout.to_slots()?)
    }

    /// The number of sequence positions the cache planes hold.
    pub(crate) fn rows(&self) -> usize {
        self.slots.rows
    }

    /// The buffers a sequence cannot cut back to an earlier position: the rings and the records.
    pub(crate) fn running(&self) -> impl Iterator<Item = &B> {
        self.ring.iter().chain(self.record.iter())
    }

    /// Every carried buffer.
    pub(crate) fn buffers(&self) -> impl Iterator<Item = &B> {
        let delta = self.ring.iter().chain(self.record.iter());
        delta.chain(self.keys.iter()).chain(self.values.iter())
    }

    /// Queues the zeros of a new sequence on `stream` for device `D`.
    pub(crate) fn reset_on<D: Device<Buffer = B>>(
        &self,
        stream: &D::Stream,
    ) -> Result<(), EngError> {
        self.buffers()
            .try_for_each(|buffer| D::zero_buffer(buffer, stream))
    }
}

impl State<DefaultBuffer> {
    /// Queues the zeros of a new sequence on `stream`.
    pub(crate) fn reset(&self, stream: &<DefaultDevice as Device>::Stream) -> Result<(), EngError> {
        self.reset_on::<DefaultDevice>(stream)
    }
}

#[cfg(feature = "native-cuda")]
impl State<DeviceBuffer> {
    fn missing(what: &str) -> EngError {
        EngError::BadRequest(format!("the step carries no {what} for this visit"))
    }

    /// The ring and the record of delta-rule slot `slot`, sized by `layer`.
    pub(crate) fn delta(&self, slot: usize, layer: &Delta<'_>) -> Result<DeltaState<'_>, EngError> {
        let (ring, record) = (layer.ring_floats() * 4, layer.record_floats() * 4);
        let (Some(rings), Some(records)) = (&self.ring, &self.record) else {
            return Err(Self::missing("delta-rule state"));
        };
        Ok(DeltaState {
            ring: rings.range(slot * ring, ring)?,
            record: records.range(slot * record, record)?,
            context: self.slots.rows,
        })
    }

    /// The key and value planes of attention slot `slot`.
    pub(crate) fn cache(&self, slot: usize) -> Result<Cache<'_>, EngError> {
        match (self.keys.get(slot), self.values.get(slot)) {
            (Some(k), Some(v)) => Ok(Cache {
                k,
                v,
                rows: self.slots.rows,
            }),
            _ => Err(Self::missing("attention cache")),
        }
    }

    /// The buffer of every ring and the buffer of every record.
    #[cfg(test)]
    pub(crate) fn delta_buffers(&self) -> Result<(&DeviceBuffer, &DeviceBuffer), EngError> {
        match (&self.ring, &self.record) {
            (Some(rings), Some(records)) => Ok((rings, records)),
            _ => Err(Self::missing("delta-rule state")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_format::{KvFormat, KvRowShape};
    use crate::family::step::layout::KV_INT8_G32;
    use crate::family::step::scratch::Count;

    #[test]
    fn from_layout_matches_new_and_layout_byte_totals() {
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        for format in [KvFormat::F16, KV_INT8_G32] {
            let layout = StepStateLayout::builder(1_024)
                .recurrent(8, 3 * 512, 16 * 64 * 64)
                .attention_uniform(4, format, shape, None)
                .finalize()
                .unwrap();
            let from_layout_count = Count::default();
            let _ = State::from_layout(&from_layout_count, &layout).unwrap();

            let slots = layout.to_slots().unwrap();
            let from_slots_count = Count::default();
            let _ = State::new(&from_slots_count, slots).unwrap();

            assert_eq!(from_layout_count.total(), from_slots_count.total());
            let expected = layout.recurrent_exact_bytes() as u64
                + 2 * (slots.attend as u64) * (slots.plane as u64);
            assert_eq!(from_layout_count.total(), expected);
        }
    }
}
