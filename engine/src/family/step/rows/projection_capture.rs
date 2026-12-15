//! Test-only, synchronous capture for eager traced walks. Never wrap graph capture or timing.
use crate::EngError;
use crate::kernels::cuda::{DeviceBuffer, DeviceStream, NativeWeight};
use std::cell::RefCell;

struct Target {
    // Identity only. The scope borrows the weights; the address is never dereferenced.
    weight: *const NativeWeight,
    visits: Vec<Vec<f32>>,
}

thread_local! {
    static TARGETS: RefCell<Vec<Target>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn during(weights: &[&NativeWeight], walk: impl FnOnce()) -> Vec<Vec<Vec<f32>>> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TARGETS.with_borrow_mut(Vec::clear);
        }
    }
    TARGETS.with_borrow_mut(|targets| {
        assert!(targets.is_empty() && !weights.is_empty());
        targets.extend(weights.iter().map(|&weight| Target {
            weight,
            visits: Vec::new(),
        }));
    });
    let _reset = Reset;
    walk();
    TARGETS.with_borrow_mut(|targets| targets.drain(..).map(|t| t.visits).collect())
}

pub(super) fn observe(
    stream: &DeviceStream,
    weight: &NativeWeight,
    input: Option<&DeviceBuffer>,
    n: usize,
) -> Result<(), EngError> {
    TARGETS.with_borrow_mut(|targets| {
        let Some(target) = targets.iter_mut().find(|t| std::ptr::eq(t.weight, weight)) else {
            return Ok(());
        };
        let input = input.expect("capture requires a producer writing f32 rows");
        let mut bytes = vec![0; n * weight.k() * 4];
        input.read_at(stream, 0, &mut bytes)?;
        let row = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        target.visits.push(row);
        Ok(())
    })
}
