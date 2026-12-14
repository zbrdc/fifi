//! Test-only observation of conventional DeviceBuffer backing. Excludes VMM,
//! the allocation cache, pinned host bytes and opaque CUDA allocations.

use std::{cell::RefCell, collections::BTreeMap, ffi::c_int};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Bytes {
    live: usize,
    peak: usize,
}

thread_local! {
    static ACTIVE: RefCell<Option<BTreeMap<c_int, Bytes>>> = const { RefCell::new(None) };
}

pub(crate) struct AllocationProbe {
    // Updates and destruction must run on the CUDA test thread.
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl AllocationProbe {
    /// Start before creating contexts, in a dedicated test process.
    pub(crate) fn start() -> Self {
        assert_eq!(super::live_device_bytes(), 0);
        Self::start_local()
    }

    fn start_local() -> Self {
        ACTIVE.with_borrow_mut(|a| {
            assert!(a.is_none());
            *a = Some(BTreeMap::new());
        });
        Self {
            _thread: std::marker::PhantomData,
        }
    }

    pub(crate) fn phase_peak(&self, card: c_int) -> usize {
        ACTIVE.with_borrow(|a| a.as_ref().unwrap()[&card].peak)
    }

    pub(crate) fn assert_no_allocation_since_checkpoint(&self) {
        ACTIVE.with_borrow(|a| {
            for (card, bytes) in a.as_ref().unwrap() {
                assert_eq!(
                    bytes.peak, bytes.live,
                    "transient allocation on card {card}"
                );
            }
        });
    }

    /// Reconcile with CUDA's existing process-wide buffer counter. This does
    /// not reconcile driver allocations or NVML samples.
    pub(crate) fn checkpoint(&self, phase: &str) {
        self.checkpoint_with_live(phase, super::live_device_bytes());
    }

    fn checkpoint_with_live(&self, phase: &str, expected_live: usize) {
        ACTIVE.with_borrow_mut(|a| {
            let cards = a.as_mut().unwrap();
            let live: usize = cards.values().map(|b| b.live).sum();
            assert_eq!(live, expected_live);
            for (card, b) in cards {
                eprintln!(
                    "allocation probe: phase={phase} card={card} live_bytes={} phase_peak_bytes={}",
                    b.live, b.peak
                );
                b.peak = b.live;
            }
        });
    }
}

impl Drop for AllocationProbe {
    fn drop(&mut self) {
        ACTIVE.with_borrow_mut(|a| *a = None);
    }
}

pub(super) fn allocated(card: c_int, bytes: usize) {
    ACTIVE.with_borrow_mut(|a| {
        if let Some(cards) = a {
            let b = cards.entry(card).or_default();
            b.live += bytes;
            b.peak = b.peak.max(b.live);
        }
    });
}

pub(super) fn freed(card: c_int, bytes: usize) {
    ACTIVE.with_borrow_mut(|a| {
        if let Some(cards) = a {
            cards.get_mut(&card).unwrap().live -= bytes;
        }
    });
}

#[test]
fn overlapping_backing_retains_peak_per_device_and_resets_at_phase_boundary() {
    let probe = AllocationProbe::start_local();
    allocated(0, 100);
    allocated(1, 20);
    allocated(0, 48);
    freed(0, 100);
    ACTIVE.with_borrow(|a| {
        let cards = a.as_ref().unwrap();
        assert_eq!(
            cards[&0],
            Bytes {
                live: 48,
                peak: 148
            }
        );
        assert_eq!(cards[&1], Bytes { live: 20, peak: 20 });
    });
    freed(0, 48);
    freed(1, 20);
    probe.checkpoint_with_live("released", 0);
    ACTIVE.with_borrow(|a| assert!(a.as_ref().unwrap().values().all(|b| *b == Bytes::default())));
}
