use super::*;

pub(crate) struct ClippedExpertCall<'a> {
    pub(crate) x: DeviceRange<'a>,
    pub(crate) scales: DeviceRange<'a>,
    pub(crate) expert_ids: Option<(DeviceRange<'a>, usize)>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) flag: DeviceRange<'a>,
    pub(crate) shape: RowShape,
    pub(crate) caps: [f32; 2],
}

pub(crate) struct IndexedRankSumCall<'a> {
    pub(crate) x: DeviceRange<'a>,
    pub(crate) inverse_ids: Option<DeviceRange<'a>>,
    pub(crate) scales: DeviceRange<'a>,
    pub(crate) expert_ids: Option<(DeviceRange<'a>, usize)>,
    pub(crate) weights: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) flag: DeviceRange<'a>,
    pub(crate) shape: RowShape,
    pub(crate) rank: usize,
}

impl CudaContext {
    /// F32 expert activation from concatenated gate and up rows and either a per-row scale or
    /// per-expert scales indexed by `expert_ids`.
    pub(crate) fn row_clipped_expert(
        &self,
        stream: &DeviceStream,
        call: ClippedExpertCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (input, row_scales, out) =
            ffi::clipped_expert_bytes(call.shape.rows, call.shape.columns)
                .ok_or_else(geometry_error)?;
        if !call.caps.iter().all(|cap| cap.is_finite() && *cap > 0.0) {
            return Err(geometry_error());
        }
        let expert_ids = match &call.expert_ids {
            Some((ids, n_experts)) => {
                if *n_experts == 0 || *n_experts > (1usize << 20) {
                    return Err(geometry_error());
                }
                check_regions(
                    self,
                    &[
                        ("x", &call.x, input, false),
                        ("scales", &call.scales, n_experts * 4, false),
                        ("expert_ids", ids, row_scales, false),
                        ("out", &call.out, out, true),
                        ("flag", &call.flag, 4, true),
                    ],
                )?;
                Some((self.raw_range(ids)?, *n_experts))
            }
            None => {
                check_regions(
                    self,
                    &[
                        ("x", &call.x, input, false),
                        ("scales", &call.scales, row_scales, false),
                        ("out", &call.out, out, true),
                        ("flag", &call.flag, 4, true),
                    ],
                )?;
                None
            }
        };
        let raw = ffi::ClippedExpertRaw {
            x: self.raw_range(&call.x)?,
            scales: self.raw_range(&call.scales)?,
            expert_ids,
            out: self.raw_range(&call.out)?,
            flag: self.raw_range(&call.flag)?,
            rows: call.shape.rows,
            middle: call.shape.columns,
            caps: call.caps,
        };
        self.launch_on(stream, |raw_stream| {
            ffi::launch_clipped_expert(raw_stream, &raw)
        })
    }

    /// Sum routed expert rows in original rank order with separate scale and weight rounding.
    pub(crate) fn row_indexed_rank_sum(
        &self,
        stream: &DeviceStream,
        call: IndexedRankSumCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (input, out) = ffi::rank_sum_bytes(call.shape.rows, call.shape.columns, call.rank)
            .ok_or_else(geometry_error)?;
        let metadata = call.shape.rows * call.rank * 4;
        let scales_need = match &call.expert_ids {
            Some((_, n_experts)) => {
                if *n_experts == 0 || *n_experts > (1usize << 20) {
                    return Err(geometry_error());
                }
                n_experts * 4
            }
            None => metadata,
        };
        let mut regions = [("x", &call.x, input, false); 7];
        let mut n = 1;
        if let Some(inv) = &call.inverse_ids {
            regions[n] = ("inverse_ids", inv, metadata, false);
            n += 1;
        }
        regions[n] = ("scales", &call.scales, scales_need, false);
        n += 1;
        if let Some((ids, _)) = &call.expert_ids {
            regions[n] = ("expert_ids", ids, metadata, false);
            n += 1;
        }
        regions[n] = ("weights", &call.weights, metadata, false);
        regions[n + 1] = ("out", &call.out, out, true);
        regions[n + 2] = ("flag", &call.flag, 4, true);
        check_regions(self, &regions[..n + 3])?;
        let raw = ffi::IndexedRankSumRaw {
            x: self.raw_range(&call.x)?,
            inverse_ids: call
                .inverse_ids
                .as_ref()
                .map(|inv| self.raw_range(inv))
                .transpose()?,
            scales: self.raw_range(&call.scales)?,
            expert_ids: call
                .expert_ids
                .as_ref()
                .map(|(ids, n)| Ok::<_, EngError>((self.raw_range(ids)?, *n)))
                .transpose()?,
            weights: self.raw_range(&call.weights)?,
            out: self.raw_range(&call.out)?,
            flag: self.raw_range(&call.flag)?,
            rows: call.shape.rows,
            columns: call.shape.columns,
            rank: call.rank,
        };
        self.launch_on(stream, |raw_stream| {
            ffi::launch_indexed_rank_sum(raw_stream, &raw)
        })
    }
}
