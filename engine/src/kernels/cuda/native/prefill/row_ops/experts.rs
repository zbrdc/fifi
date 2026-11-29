use super::*;

pub(in crate::kernels::cuda) fn clipped_expert_bytes(
    rows: usize,
    middle: usize,
) -> Option<(usize, usize, usize)> {
    let (out, scales) = row_pow2_geometry(rows, middle)?;
    let input = row_pow2_geometry(rows, middle.checked_mul(2)?)?.0;
    Some((input, scales, out))
}

pub(in crate::kernels::cuda) struct ClippedExpertRaw<'a> {
    pub(in crate::kernels::cuda) x: RawRange<'a>,
    pub(in crate::kernels::cuda) scales: RawRange<'a>,
    pub(in crate::kernels::cuda) expert_ids: Option<(RawRange<'a>, usize)>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) flag: RawRange<'a>,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) middle: usize,
    pub(in crate::kernels::cuda) caps: [f32; 2],
}

pub(in crate::kernels::cuda) struct IndexedRankSumRaw<'a> {
    pub(in crate::kernels::cuda) x: RawRange<'a>,
    pub(in crate::kernels::cuda) inverse_ids: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) scales: RawRange<'a>,
    pub(in crate::kernels::cuda) expert_ids: Option<(RawRange<'a>, usize)>,
    pub(in crate::kernels::cuda) weights: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) flag: RawRange<'a>,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) columns: usize,
    pub(in crate::kernels::cuda) rank: usize,
}

#[repr(C)]
struct ClippedExpertArgs {
    x: *const f32,
    x_bytes: usize,
    scales: *const f32,
    scales_bytes: usize,
    out: *mut f32,
    out_bytes: usize,
    flag: *mut u32,
    flag_bytes: usize,
    rows: usize,
    middle: usize,
    gate_cap: f32,
    up_cap: f32,
    expert_ids: *const i32,
    expert_ids_bytes: usize,
    n_experts: usize,
}

#[repr(C)]
struct IndexedRankSumArgs {
    x: *const f32,
    x_bytes: usize,
    inverse_ids: *const i32,
    inverse_ids_bytes: usize,
    scales: *const f32,
    scales_bytes: usize,
    weights: *const f32,
    weights_bytes: usize,
    out: *mut f32,
    out_bytes: usize,
    flag: *mut u32,
    flag_bytes: usize,
    rows: usize,
    columns: usize,
    rank: usize,
    expert_ids: *const i32,
    expert_ids_bytes: usize,
    n_experts: usize,
}

const _: () = assert!(
    size_of::<ClippedExpertArgs>() == 112
        && offset_of!(ClippedExpertArgs, gate_cap) == 80
        && offset_of!(ClippedExpertArgs, expert_ids) == 88
        && offset_of!(ClippedExpertArgs, n_experts) == 104
        && size_of::<IndexedRankSumArgs>() == 144
        && offset_of!(IndexedRankSumArgs, rank) == 112
        && offset_of!(IndexedRankSumArgs, expert_ids) == 120
        && offset_of!(IndexedRankSumArgs, n_experts) == 136
);

unsafe extern "C" {
    fn inference_cuda_row_clipped_expert_launch(
        args: *const ClippedExpertArgs,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    fn inference_cuda_row_indexed_rank_sum_launch(
        args: *const IndexedRankSumArgs,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) fn launch_clipped_expert(
    stream: &RawStream,
    call: &ClippedExpertRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (input, row_scales, out) =
        clipped_expert_bytes(call.rows, call.middle).ok_or_else(invalid_argument)?;
    if !call.caps.iter().all(|cap| cap.is_finite() && *cap > 0.0) {
        return Err(invalid_argument());
    }
    let (ids_ptr, ids_bytes, n_experts) = match &call.expert_ids {
        Some((ids, n_experts)) => {
            if *n_experts == 0 || *n_experts > (1usize << 20) {
                return Err(invalid_argument());
            }
            check_regions(&[
                (&call.x, input, false),
                (&call.scales, n_experts * 4, false),
                (ids, row_scales, false),
                (&call.out, out, true),
                (&call.flag, 4, true),
            ])?;
            (ids.address().cast_const().cast(), ids.bytes(), *n_experts)
        }
        None => {
            check_regions(&[
                (&call.x, input, false),
                (&call.scales, row_scales, false),
                (&call.out, out, true),
                (&call.flag, 4, true),
            ])?;
            (std::ptr::null(), 0, 0)
        }
    };
    let args = ClippedExpertArgs {
        x: call.x.address().cast_const().cast(),
        x_bytes: call.x.bytes(),
        scales: call.scales.address().cast_const().cast(),
        scales_bytes: call.scales.bytes(),
        out: call.out.address().cast(),
        out_bytes: call.out.bytes(),
        flag: call.flag.address().cast(),
        flag_bytes: call.flag.bytes(),
        rows: call.rows,
        middle: call.middle,
        gate_cap: call.caps[0],
        up_cap: call.caps[1],
        expert_ids: ids_ptr,
        expert_ids_bytes: ids_bytes,
        n_experts,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: ranges are live, sized and disjoint for writes. C rechecks all ranges.
    let status =
        unsafe { inference_cuda_row_clipped_expert_launch(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn launch_indexed_rank_sum(
    stream: &RawStream,
    call: &IndexedRankSumRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (input, out) =
        rank_sum_bytes(call.rows, call.columns, call.rank).ok_or_else(invalid_argument)?;
    let metadata = call.rows * call.rank * 4;
    let (scales_need, ids_ptr, ids_bytes, n_experts) = match &call.expert_ids {
        Some((ids, n_experts)) => {
            if *n_experts == 0 || *n_experts > (1usize << 20) {
                return Err(invalid_argument());
            }
            (
                n_experts * 4,
                ids.address().cast_const().cast(),
                ids.bytes(),
                *n_experts,
            )
        }
        None => (metadata, std::ptr::null(), 0, 0),
    };
    let mut regions = [(&call.x, input, false); 7];
    let mut n = 1;
    if let Some(inv) = &call.inverse_ids {
        regions[n] = (inv, metadata, false);
        n += 1;
    }
    regions[n] = (&call.scales, scales_need, false);
    n += 1;
    if let Some((ids, _)) = &call.expert_ids {
        regions[n] = (ids, metadata, false);
        n += 1;
    }
    regions[n] = (&call.weights, metadata, false);
    regions[n + 1] = (&call.out, out, true);
    regions[n + 2] = (&call.flag, 4, true);
    check_regions(&regions[..n + 3])?;
    let (inv_ptr, inv_bytes) = match &call.inverse_ids {
        Some(inv) => (inv.address().cast_const().cast(), inv.bytes()),
        None => (std::ptr::null(), 0),
    };
    let args = IndexedRankSumArgs {
        x: call.x.address().cast_const().cast(),
        x_bytes: call.x.bytes(),
        inverse_ids: inv_ptr,
        inverse_ids_bytes: inv_bytes,
        scales: call.scales.address().cast_const().cast(),
        scales_bytes: call.scales.bytes(),
        weights: call.weights.address().cast_const().cast(),
        weights_bytes: call.weights.bytes(),
        out: call.out.address().cast(),
        out_bytes: call.out.bytes(),
        flag: call.flag.address().cast(),
        flag_bytes: call.flag.bytes(),
        rows: call.rows,
        columns: call.columns,
        rank: call.rank,
        expert_ids: ids_ptr,
        expert_ids_bytes: ids_bytes,
        n_experts,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: the ranges and stream are live. The kernel bounds every index.
    let status =
        unsafe { inference_cuda_row_indexed_rank_sum_launch(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}
