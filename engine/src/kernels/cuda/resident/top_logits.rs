//! Test-only reduction: log-softmax over the full row, with exactly five entries read back.
use crate::EngError;
use crate::kernels::cuda::context::{CudaContext, DeviceRange, DeviceStream, require_fit};
use crate::kernels::cuda::native::resident::top_logits;

impl CudaContext {
    pub(crate) fn top_logits(
        &self,
        stream: &DeviceStream,
        row: DeviceRange<'_>,
        n: usize,
    ) -> Result<[(u32, f32); 5], EngError> {
        self.ensure_usable()?;
        if !(5..=4_194_304).contains(&n) {
            return Err(EngError::BadRequest(
                "top-five trace requires 5 to 4194304 logits".to_owned(),
            ));
        }
        require_fit("logits", &row, n * 4, 4)?;
        let x = self.raw_range(&row)?;
        let out = self.upload(&[0u8; 44])?;
        let range = out.range(0, 44)?;
        let raw = self.raw_range(&range)?;
        self.launch_on(stream, |s| top_logits::launch(s, raw, x, n))?;
        stream.synchronize()?;
        let mut bytes = [0u8; 44];
        self.download(&out, &mut bytes)?;
        if bytes[40..] != [0; 4] {
            return Err(EngError::BadRequest(
                "top-five trace found non-finite logits".to_owned(),
            ));
        }
        let mut top = [(0, 0.0); 5];
        for (i, entry) in top.iter_mut().enumerate() {
            let id = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("id word"));
            let lp = f32::from_le_bytes(
                bytes[20 + i * 4..24 + i * 4]
                    .try_into()
                    .expect("logprob word"),
            );
            if id as usize >= n || !lp.is_finite() {
                return Err(EngError::BadRequest("invalid top-five trace".to_owned()));
            }
            *entry = (id, lp);
        }
        Ok(top)
    }
}

/// One compact device row score: the selected token's log-probability, the full-row entropy,
/// the selected-token margin from argmax (`max - selected`), and a bounded top report
/// (`top[..top_len]`). Nothing reads the row back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RowScore {
    pub(crate) selected_logprob: f32,
    pub(crate) entropy: f32,
    pub(crate) argmax: u32,
    pub(crate) runner_up: u32,
    pub(crate) margin: f32,
    pub(crate) top: [(u32, f32); 5],
    pub(crate) top_len: usize,
}

impl CudaContext {
    /// Scores one row on the device through the shared top-logits reduction. `-inf` masks are
    /// skipped; NaN, `+inf`, a masked selected token, and a row with fewer than two unmasked ids
    /// are refused. The host receives 60 bytes, never the vocabulary row.
    /// Queues the compact row-score launch without allocating, copying, or synchronizing. This is
    /// the capture-legal half of [`Self::row_score`]; the caller owns the 60-byte output buffer
    /// and reads it after the stream is synchronized. It performs no readback itself.
    pub(crate) fn row_score_launch(
        &self,
        stream: &DeviceStream,
        row: DeviceRange<'_>,
        n: usize,
        selected: u32,
        out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !(2..=4_194_304).contains(&n) {
            return Err(EngError::BadRequest(
                "row score requires 2 to 4194304 logits".to_owned(),
            ));
        }
        if usize::try_from(selected).map_or(true, |token| token >= n) {
            return Err(EngError::BadRequest(
                "row score selected token is outside the row".to_owned(),
            ));
        }
        require_fit("logits", &row, n * 4, 4)?;
        require_fit("row score output", &out, 60, 4)?;
        let x = self.raw_range(&row)?;
        let raw = self.raw_range(&out)?;
        self.launch_on(stream, |s| top_logits::launch_score(s, raw, x, n, selected))
    }

    pub(crate) fn row_score(
        &self,
        stream: &DeviceStream,
        row: DeviceRange<'_>,
        n: usize,
        selected: u32,
    ) -> Result<RowScore, EngError> {
        let out = self.upload(&[0u8; 60])?;
        self.row_score_launch(stream, row, n, selected, out.range(0, 60)?)?;
        stream.synchronize()?;
        let mut bytes = [0u8; 60];
        self.download(&out, &mut bytes)?;
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("word"));
        let float =
            |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().expect("float word"));
        let status = word(56);
        if status != 0 {
            return Err(EngError::BadRequest(match status {
                1 => "row score found a NaN or positive-infinity logit".to_owned(),
                2 => "row score has fewer than two unmasked ids".to_owned(),
                3 => "row score selected token is outside the row".to_owned(),
                4 => "row score selected a masked token".to_owned(),
                other => format!("row score failed with status {other}"),
            }));
        }
        let top_len = word(52) as usize;
        if !(2..=n.min(5)).contains(&top_len) {
            return Err(EngError::BadRequest(
                "row score returned an invalid top count".to_owned(),
            ));
        }
        let argmax = word(0);
        let runner_up = word(4);
        let selected_logprob = float(40);
        let entropy = float(44);
        let margin = float(48);
        if argmax as usize >= n || runner_up as usize >= n || argmax == runner_up {
            return Err(EngError::BadRequest(
                "row score returned invalid ids".to_owned(),
            ));
        }
        if !selected_logprob.is_finite() || !entropy.is_finite() || !margin.is_finite() {
            return Err(EngError::BadRequest(
                "row score returned a non-finite summary".to_owned(),
            ));
        }
        let mut top = [(0u32, 0.0f32); 5];
        for (index, entry) in top.iter_mut().take(top_len).enumerate() {
            let id = word(index * 4);
            let logprob = float(20 + index * 4);
            if id as usize >= n || !logprob.is_finite() {
                return Err(EngError::BadRequest(
                    "row score returned an invalid top entry".to_owned(),
                ));
            }
            *entry = (id, logprob);
        }
        Ok(RowScore {
            selected_logprob,
            entropy,
            argmax,
            runner_up,
            margin,
            top,
            top_len,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::RowScore;
    use crate::family::scoring::score_row;
    use crate::kernels::cuda::{CudaContext, DeviceStream, testkit};
    use crate::test_parity::{assert_all_finite, assert_all_finite_f64, strict_max_abs_diff_f64};

    fn assert_row_score_parity(
        ctx: &CudaContext,
        stream: &DeviceStream,
        values: &[f32],
        selected: u32,
        label: &str,
    ) -> RowScore {
        let n = values.len();
        let row = testkit::upload_f32(ctx, values);
        let range = row.range(0, n * 4).expect("row");
        let got = ctx
            .row_score(stream, range, n, selected)
            .expect("device score");
        let want = score_row(0, values, n, selected, 5).expect("host score");
        assert_eq!(got.argmax, want.argmax, "{label}: argmax");
        assert_eq!(got.runner_up, want.runner_up, "{label}: runner_up");
        let got_summary = [
            f64::from(got.selected_logprob),
            f64::from(got.entropy),
            f64::from(got.margin),
        ];
        let want_summary = [want.logprob, want.entropy, want.margin];
        assert_all_finite_f64(&format!("{label} got_summary"), &got_summary);
        assert_all_finite_f64(&format!("{label} want_summary"), &want_summary);
        assert!(
            strict_max_abs_diff_f64(&got_summary, &want_summary) < 1e-6,
            "{label}: summary mismatch got={got_summary:?} want={want_summary:?}"
        );
        assert_eq!(got.top_len, want.top_logprobs.len(), "{label}: top_len");
        let mut got_lp = Vec::with_capacity(got.top_len);
        let mut want_lp = Vec::with_capacity(got.top_len);
        for (index, &(id, logprob)) in got.top[..got.top_len].iter().enumerate() {
            assert_eq!(
                id, want.top_logprobs[index].token,
                "{label}: top id[{index}]"
            );
            assert_all_finite(&format!("{label} top lp[{index}]"), &[logprob]);
            got_lp.push(f64::from(logprob));
            want_lp.push(want.top_logprobs[index].logprob);
        }
        assert!(
            strict_max_abs_diff_f64(&got_lp, &want_lp) < 1e-6,
            "{label}: top logprob mismatch got={got_lp:?} want={want_lp:?}"
        );
        for &unused in &got.top[got.top_len..] {
            assert_eq!(
                unused,
                (0, 0.0),
                "{label}: unused top slot must remain zero"
            );
        }
        got
    }

    #[test]
    fn compact_row_score_matches_the_host_reference_with_masks() {
        if !testkit::device_present("compact row score qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let values = [
            2.0_f32,
            f32::NEG_INFINITY,
            1.0,
            f32::NEG_INFINITY,
            0.5,
            0.0,
            -1.0,
            -2.0,
        ];
        let n = values.len();
        let got = assert_row_score_parity(&ctx, &stream, &values, 2, "six_unmasked_with_masks");
        assert_eq!(got.top_len, 5);
        let row = testkit::upload_f32(&ctx, &values);
        let range = row.range(0, n * 4).expect("row");
        assert!(
            ctx.row_score(&stream, range, n, 1).is_err(),
            "masked selected"
        );
        let bad = testkit::upload_f32(&ctx, &[f32::NAN; 8]);
        assert!(
            ctx.row_score(&stream, bad.range(0, 32).expect("row"), 8, 0)
                .is_err()
        );
    }

    #[test]
    fn compact_row_score_handles_fewer_than_five_unmasked_and_refuses_invalid_inputs() {
        if !testkit::device_present("compact row score boundary qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");

        let two_unmasked = [f32::NEG_INFINITY, 1.5_f32, f32::NEG_INFINITY, -0.5];
        let got_two = assert_row_score_parity(&ctx, &stream, &two_unmasked, 3, "two_unmasked");
        assert_eq!(got_two.top_len, 2);

        let three_tied = [1.0_f32, f32::NEG_INFINITY, 1.0, 0.25, f32::NEG_INFINITY];
        let got_three =
            assert_row_score_parity(&ctx, &stream, &three_tied, 2, "three_unmasked_tied");
        assert_eq!(got_three.top_len, 3);
        assert_eq!(got_three.margin, 0.0);

        // Fewer than two unmasked logits (both zero and one unmasked) must fail status == 2.
        for (label, bad_masked) in [
            ("all_masked", [f32::NEG_INFINITY; 4]),
            (
                "one_unmasked",
                [f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY, f32::NEG_INFINITY],
            ),
        ] {
            let dev = testkit::upload_f32(&ctx, &bad_masked);
            let err = ctx
                .row_score(&stream, dev.range(0, 16).expect("row"), 4, 1)
                .unwrap_err();
            assert!(
                err.describe().contains("fewer than two unmasked ids"),
                "{label}: {err:?}"
            );
        }

        // Positive infinity must fail status == 1.
        let pos_inf = testkit::upload_f32(&ctx, &[1.0, f32::INFINITY, 0.0, -1.0]);
        let inf_err = ctx
            .row_score(&stream, pos_inf.range(0, 16).expect("row"), 4, 0)
            .unwrap_err();
        assert!(
            inf_err.describe().contains("NaN or positive-infinity"),
            "{inf_err:?}"
        );

        // Host-side range and bound validation.
        let small = testkit::upload_f32(&ctx, &[1.0, 2.0, 3.0, 4.0]);
        let small_range = small.range(0, 16).expect("row");
        assert!(ctx.row_score(&stream, small_range, 1, 0).is_err());
        assert!(ctx.row_score(&stream, small_range, 4, 4).is_err());
        let short_range = small.range(0, 12).expect("short");
        assert!(ctx.row_score(&stream, short_range, 4, 0).is_err());
    }

    #[test]
    fn top_logits_uses_the_complete_row_and_breaks_ties_by_id() {
        use crate::kernels::cuda::{CudaContext, testkit};
        if !testkit::device_present("top five qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let row = testkit::upload_f32(&ctx, &[0.0; 32]);
        let top = ctx
            .top_logits(&stream, row.range(0, 128).expect("row"), 32)
            .expect("top five");
        for (rank, (id, logprob)) in top.iter().enumerate() {
            assert_eq!(*id, rank as u32);
            assert!((logprob + 32.0f32.ln()).abs() < 1e-6);
        }
        assert!(
            ctx.top_logits(&stream, row.range(0, 128).expect("row"), 4)
                .is_err()
        );
        let mut values = [0.0; 32];
        values[31] = 2.0;
        values[28] = 1.0;
        values[29] = 1.0;
        values[1] = -1.0;
        let varied = testkit::upload_f32(&ctx, &values);
        let top = ctx
            .top_logits(&stream, varied.range(0, 128).expect("row"), 32)
            .expect("top five");
        assert_eq!(top.map(|entry| entry.0), [31, 28, 29, 0, 2]);
        let normalizer = (2.0f64.exp() + 2.0 * 1.0f64.exp() + (-1.0f64).exp() + 28.0).ln();
        for (id, logprob) in top {
            assert!(
                (f64::from(logprob) - (f64::from(values[id as usize]) - normalizer)).abs() < 1e-6
            );
        }
        let bad = testkit::upload_f32(&ctx, &[f32::NAN; 32]);
        assert!(
            ctx.top_logits(&stream, bad.range(0, 128).expect("row"), 32)
                .is_err()
        );
    }

    #[test]
    fn compact_row_score_breaks_ties_by_id_and_is_repeatable() {
        if !testkit::device_present("compact row score tie qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let values = [0.0_f32; 8];
        let first = assert_row_score_parity(&ctx, &stream, &values, 0, "all_tied");
        assert_eq!(first.argmax, 0);
        assert_eq!(first.runner_up, 1);
        assert_eq!(first.margin, 0.0);
        for _ in 0..4 {
            let again = assert_row_score_parity(&ctx, &stream, &values, 0, "all_tied_repeat");
            assert_eq!(again, first);
        }
    }

    #[test]
    fn compact_row_score_stays_finite_for_extreme_logits() {
        if !testkit::device_present("compact row score extreme qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let values = [1.0e30_f32, 0.0, -1.0e30, 1.0e30, -1.0e30, 0.0, 0.0, 0.0];
        let n = values.len();
        let row = testkit::upload_f32(&ctx, &values);
        let got = ctx
            .row_score(&stream, row.range(0, n * 4).expect("row"), n, 2)
            .expect("device score");
        let want = score_row(0, &values, n, 2, 5).expect("host score");
        assert_eq!(got.argmax, want.argmax);
        assert_eq!(got.runner_up, want.runner_up);
        for (label, device, host) in [
            ("selected", f64::from(got.selected_logprob), want.logprob),
            ("entropy", f64::from(got.entropy), want.entropy),
            ("margin", f64::from(got.margin), want.margin),
        ] {
            assert!(device.is_finite(), "{label}: device value is not finite");
            assert!(host.is_finite(), "{label}: host value is not finite");
            let scale = host.abs().max(1.0);
            assert!(
                (device - host).abs() / scale < 1e-6,
                "{label}: got {device} want {host}"
            );
        }
    }

    #[test]
    fn compact_row_score_replays_through_a_cuda_graph() {
        if !testkit::device_present("compact row score graph replay qualification") {
            return;
        }
        use crate::kernels::cuda::context::CapturePlan;
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let values = [2.0_f32, -f32::INFINITY, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0];
        let n = values.len();
        let row = testkit::upload_f32(&ctx, &values);
        let out = testkit::upload_filled(&ctx, 0, 60);
        let row_range = row.range(0, n * 4).expect("row");
        let out_range = out.range(0, 60).expect("out");
        // Warm the module eagerly; a first launch loads it, which a capture forbids.
        ctx.row_score_launch(&stream, row_range, n, 2, out_range)
            .expect("warm");
        stream.synchronize().expect("drain");
        let pins = [&row, &out];
        let (graph, ()) = ctx
            .capture(
                &stream,
                CapturePlan {
                    pins: &pins,
                    holds: Vec::new(),
                },
                || ctx.row_score_launch(&stream, row_range, n, 2, out_range),
            )
            .expect("capture");
        for _ in 0..3 {
            graph.launch(&stream).expect("replay");
            stream.synchronize().expect("replay drain");
            let mut bytes = [0u8; 60];
            ctx.download(&out, &mut bytes).expect("read");
            let selected = f32::from_le_bytes(bytes[40..44].try_into().expect("selected"));
            let entropy = f32::from_le_bytes(bytes[44..48].try_into().expect("entropy"));
            let margin = f32::from_le_bytes(bytes[48..52].try_into().expect("margin"));
            assert!(selected.is_finite() && entropy.is_finite() && margin.is_finite());
            assert_eq!(
                u32::from_le_bytes(bytes[56..60].try_into().expect("status")),
                0
            );
        }
    }
}
