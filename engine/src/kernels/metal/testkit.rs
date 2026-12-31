//! Deterministic test data and the shared fixtures of the Metal kernels' device tests. The module
//! holds the generator of the CUDA testkit, a context, and the padded buffers with their sentinels.

use crate::kernels::metal::{DeviceBuffer, DeviceRange, MetalContext};

/// The sentinel bytes around the used bytes of every buffer of a device test.
const PAD: usize = 1024;
/// A NaN with a payload: an element a call must not write keeps it. No arithmetic of a kernel turns
/// the NaN into another pattern by accident.
pub(crate) const SENT_BITS: u32 = 0x7fc0_dead;
const SENT: [u8; 4] = SENT_BITS.to_le_bytes();

/// Deterministic xorshift64* generator for the test data of the kernels. The kernel test modules
/// draw from it instead of keeping local copies. One seed always gives one sequence, so a failing
/// case replays.
pub(crate) struct Rng(u64);

impl Rng {
    /// The all-zero state is a fixed point of xorshift, so seed 0 maps to a fixed non-zero
    /// state.
    pub(crate) fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A uniform value in [0, 1): the top 53 bits of `next_u64` over 2^53. Every result is an
    /// exact f64 and 1.0 is never drawn.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// An approximately standard normal value: the sum of 12 `unit` draws minus 6 (mean 0,
    /// variance 1, support [-6, 6]). The Irwin-Hall sum is enough for test inputs and keeps the
    /// sequence a pure function of the seed.
    pub(crate) fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }
}

/// A Metal context for a test. The process has two adapter leases, so the tests that hold one
/// run one after the other (`--test-threads=1`). A test that fails while it holds a context
/// leaves the backend terminal. The next context starts from a usable backend. A native failure
/// keeps it terminal.
pub(crate) struct Rig {
    pub(crate) ctx: MetalContext,
}

impl Rig {
    pub(crate) fn new() -> Self {
        Self {
            ctx: MetalContext::new().expect("a Metal context"),
        }
    }
}

/// `bytes` bytes of the sentinel pattern.
pub(crate) fn sentinel(bytes: usize) -> Vec<u8> {
    SENT.iter().copied().cycle().take(bytes).collect()
}

/// The little-endian bytes of f32 values.
pub(crate) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The f32 values of little-endian bytes. The function omits a partial float at the end.
pub(crate) fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Device bytes between two sentinels. `extra` shifts the first data byte past the allocation start
/// to test alignments.
pub(crate) struct Padded {
    buf: DeviceBuffer,
    lead: usize,
    len: usize,
}

impl Padded {
    pub(crate) fn new(ctx: &MetalContext, data: &[u8], extra: usize) -> Self {
        let lead = PAD + extra;
        let mut bytes = sentinel(lead);
        bytes.extend_from_slice(data);
        bytes.extend_from_slice(&sentinel(PAD));
        Self {
            buf: ctx.upload(&bytes).expect("an upload"),
            lead,
            len: data.len(),
        }
    }

    pub(crate) fn range(&self, skip: usize, bytes: usize) -> DeviceRange<'_> {
        self.buf.range(self.lead + skip, bytes).expect("a range")
    }

    pub(crate) fn all(&self) -> DeviceRange<'_> {
        self.range(0, self.len)
    }

    /// The data bytes. The sentinels around them must be intact.
    pub(crate) fn read(&self, what: &str) -> Vec<u8> {
        let all = self
            .buf
            .read(0, self.lead + self.len + PAD)
            .expect("a read");
        let (lead, rest) = all.split_at(self.lead);
        let (data, trail) = rest.split_at(self.len);
        assert!(
            lead == sentinel(self.lead),
            "{what}: the sentinel before the used bytes changed"
        );
        assert!(
            trail == sentinel(PAD),
            "{what}: the sentinel after the used bytes changed"
        );
        data.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        sync::atomic::{AtomicBool, Ordering},
    };

    use super::*;
    use crate::EngError;
    use crate::kernels::metal::{NATIVE_FAILED, TERMINAL, guard::DispatchGuard};

    /// A test that fails while it holds a context leaves the backend terminal and its lease slot
    /// reserved. The release runs while the thread unwinds, and a dispatch guard latches the flag
    /// then. A failure under a held guard also poisons the dispatch mutex. Two such tests must
    /// not keep the next one from its context, and a live lease must still count.
    ///
    /// The assertion on the latch pins the production behaviour of today. A root fix that stops
    /// latching during an unwind must update it.
    #[test]
    fn failed_tests_leave_the_backend_of_the_next_one_usable() {
        let _held = Rig::new();
        let mut failures = Vec::new();
        for hold_guard in [false, true] {
            failures.push(catch_unwind(AssertUnwindSafe(|| {
                let _rig = Rig::new();
                let _dispatch = if hold_guard {
                    Some(DispatchGuard::enter(&TERMINAL))
                } else {
                    None
                };
                // A failed assertion unwinds the same way, without the message of the panic hook.
                std::panic::resume_unwind(Box::new("a failing assertion"));
            })));
        }
        assert!(failures.iter().all(Result::is_err));
        assert!(
            TERMINAL.load(Ordering::Acquire),
            "the release of a failed test latches the backend"
        );
        let _next = Rig::new();
        assert!(!TERMINAL.load(Ordering::Acquire));
        // The lease of the live context still fills its slot: the cap holds after the reset.
        assert_eq!(
            MetalContext::new().expect_err("a third adapter"),
            EngError::Backend {
                operation: "metal initialize",
                message: "this process already holds two Metal adapter leases".into(),
            }
        );
    }

    /// A panic under a guard on another flag poisons the dispatch mutex without latching the
    /// process flag. The next context still starts from a usable backend.
    #[test]
    fn a_poisoned_guard_on_another_flag_leaves_the_next_context_usable() {
        static OTHER: AtomicBool = AtomicBool::new(false);
        let failed = catch_unwind(AssertUnwindSafe(|| {
            let _dispatch = DispatchGuard::enter(&OTHER);
            std::panic::resume_unwind(Box::new("a failure under a held guard"));
        }));
        assert!(failed.is_err());
        assert!(
            !TERMINAL.load(Ordering::Acquire),
            "only the other flag was latched"
        );
        let _next = Rig::new();
        assert!(!TERMINAL.load(Ordering::Acquire));
    }

    /// A native failure keeps the backend terminal for the rest of the process, as in production.
    /// The marker stands for such a failure here, and the guard restores it even on a panic.
    #[test]
    fn a_native_failure_keeps_the_backend_terminal() {
        struct Clear(bool);
        impl Drop for Clear {
            fn drop(&mut self) {
                NATIVE_FAILED.store(self.0, Ordering::Release);
                TERMINAL.store(false, Ordering::Release);
            }
        }
        let _clear = Clear(NATIVE_FAILED.swap(true, Ordering::AcqRel));
        TERMINAL.store(true, Ordering::Release);
        let refused = MetalContext::new().expect_err("a terminal backend admits no lease");
        assert_eq!(
            refused,
            EngError::Backend {
                operation: "execute",
                message: "Metal backend is terminal after an earlier native failure".to_owned(),
            }
        );
        // The same latch without the marker is an unwind, and the next lease resets it.
        NATIVE_FAILED.store(false, Ordering::Release);
        let _context = MetalContext::new().expect("a context after an unwind latch");
    }
}
