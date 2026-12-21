//! Inkling switch policy binding to the shared CUDA prompt-projection router.

use std::{cell::RefCell, sync::OnceLock};

use crate::EngError;
use crate::family::inkling::inkling2::switches::Switch;
pub(super) use crate::kernels::cuda::prefill::dense_chunk_gemm::PromptExact as Exact;
use crate::kernels::cuda::prefill::dense_chunk_gemm::{
    PlaneGemm, PromptProjectPolicy, project_prompt as shared_project_prompt,
};
use crate::kernels::cuda::resident::dense_gemv::DenseGemvCall;
use crate::kernels::cuda::{CudaContext, DeviceStream};

fn flags() -> (bool, bool) {
    static FLAGS: OnceLock<(bool, bool)> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        (
            Switch::PrefillQ8RowReuse.on() || Switch::PrefillQ8Visit.on(),
            Switch::PrefillQ8RowReuseReport.on(),
        )
    })
}

pub(super) fn project_prompt(
    context: &CudaContext,
    stream: &DeviceStream,
    gemm: &RefCell<PlaneGemm>,
    calls: &[DenseGemvCall<'_>],
    exact: Exact<'_>,
) -> Result<(), EngError> {
    let (q8_row_reuse, report) = flags();
    shared_project_prompt(
        context,
        stream,
        gemm,
        calls,
        exact,
        PromptProjectPolicy {
            tensor_core: Switch::PrefillTensorCoreProjections.on(),
            q8_row_reuse,
            q6_row_reuse: Switch::PrefillQ6RowReuse.on(),
            q8_output_exact4: Switch::PrefillQ8OutputExact4.on(),
            report,
            label: "Inkling",
        },
    )
}
