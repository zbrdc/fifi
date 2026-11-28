//! Raw FFI to the device-facts entry of `native/prefill/mmq_facts.cu` (declared in
//! `native/prefill/mmq_facts.h`): the facts every MMQ glue launch needs (the
//! built architecture, the SM count, the opt-in shared memory per block). Child module of
//! `native/prefill.rs`; the safety invariants are the parent's list — this entry is not a
//! launch: it takes no stream, enqueues nothing and reads only the CUDA device attributes.
use std::ffi::c_int;

use super::{DeviceFailure, STAGE_NONE};

/// Mirror of `inference_cuda_mmq_facts` in `mmq_facts.h`, field for field (the reserved
/// word included, so the layout assert pins it).
#[repr(C)]
struct MmqFactsArgsRaw {
    device: c_int,
    cc: c_int,
    nsm: c_int,
    reserved: c_int,
    smpbo: usize,
}

const _: () = assert!(
    std::mem::size_of::<MmqFactsArgsRaw>() == 24
        && std::mem::offset_of!(MmqFactsArgsRaw, nsm) == 8
        && std::mem::offset_of!(MmqFactsArgsRaw, smpbo) == 16
);

unsafe extern "C" {
    #[link_name = "inference_cuda_mmq_device_facts"]
    fn mmq_device_facts_raw(out: *mut MmqFactsArgsRaw) -> c_int;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct MmqFactsRaw {
    pub(in crate::kernels::cuda) cc: c_int,
    pub(in crate::kernels::cuda) nsm: c_int,
    pub(in crate::kernels::cuda) smpbo: usize,
}

/// Queries the device facts of the current device. `Err` carries the C entry's status: an
/// argument refusal (unreachable here), a CUDA error code of a failed query, or the native
/// exception status.
pub(in crate::kernels::cuda) fn mmq_facts() -> Result<MmqFactsRaw, DeviceFailure> {
    let mut out = MmqFactsArgsRaw {
        device: 0,
        cc: 0,
        nsm: 0,
        reserved: 0,
        smpbo: 0,
    };
    // SAFETY: `out` is a live, correctly aligned local of the mirrored struct; the entry
    // only writes through it and copies nothing out of it. It reads no device memory and
    // needs no stream.
    let status = unsafe { mmq_device_facts_raw(&mut out) };
    if status == 0 {
        return Ok(MmqFactsRaw {
            cc: out.cc,
            nsm: out.nsm,
            smpbo: out.smpbo,
        });
    }
    Err(DeviceFailure {
        status,
        stage: STAGE_NONE,
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::c_int;

    unsafe extern "C" {
        #[link_name = "inference_cuda_mmvq_runnable_arch"]
        fn mmvq_runnable_arch_raw(cc: c_int, built: *const c_int, n_built: c_int) -> c_int;
    }

    /// The built architecture a device of `cc` runs on for the list `built` (0: none).
    fn runnable(cc: c_int, built: &[c_int]) -> c_int {
        let n_built = c_int::try_from(built.len()).expect("a short list");
        // SAFETY: `built` is a live slice of `n_built` ints; the entry only reads it.
        unsafe { mmvq_runnable_arch_raw(cc, built.as_ptr(), n_built) }
    }

    /// Host only: the wrappers hand the vendored objects the built architecture the device runs on,
    /// not the device's own cc. An sm_89 GPU with a 72,86 build runs the sm_86 cubin; a Turing GPU
    /// does not run the sm_72 one; a device below every built architecture runs nothing.
    #[test]
    fn mmvq_arch_clamps_to_the_cubin_the_device_runs() {
        // (built list, device cc, architecture to use; 0 refuses)
        let table: [(&[c_int], c_int, c_int); 18] = [
            (&[720, 860], 890, 860),
            (&[720, 860], 860, 860),
            (&[720, 860], 870, 860),
            (&[720, 860], 720, 720),
            (&[720, 860], 750, 0),
            (&[720, 860], 710, 0),
            (&[720, 860], 800, 0),
            (&[720, 860], 900, 0),
            (&[720, 860], 0, 0),
            (&[720, 860], -10, 0),
            (&[860, 720], 890, 860),
            (&[860, 890], 890, 890),
            (&[860, 890], 860, 860),
            (&[860, 890], 800, 0),
            (&[860], 890, 860),
            (&[860], 720, 0),
            (&[720], 750, 0),
            (&[], 860, 0),
        ];
        for (built, cc, want) in table {
            assert_eq!(runnable(cc, built), want, "built {built:?}, device cc {cc}");
        }
        // SAFETY: a null list is refused before it is read.
        assert_eq!(
            unsafe { mmvq_runnable_arch_raw(860, std::ptr::null(), 2) },
            0
        );
    }
}
