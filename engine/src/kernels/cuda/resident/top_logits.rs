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
/// the argmax/runner-up margin, and a bounded five-entry report. Nothing reads the row back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RowScore {
    pub(crate) selected_logprob: f32,
    pub(crate) entropy: f32,
    pub(crate) argmax: u32,
    pub(crate) runner_up: u32,
    pub(crate) margin: f32,
    pub(crate) top: [(u32, f32); 5],
}

impl CudaContext {
    /// Scores one row on the device through the shared top-logits reduction. `-inf` masks are
    /// skipped; NaN, `+inf`, a masked selected token, and a row with fewer than two unmasked ids
    /// are refused. The host receives 56 bytes, never the vocabulary row.
    pub(crate) fn row_score(
        &self,
        stream: &DeviceStream,
        row: DeviceRange<'_>,
        n: usize,
        selected: u32,
    ) -> Result<RowScore, EngError> {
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
        let x = self.raw_range(&row)?;
        let out = self.upload(&[0u8; 56])?;
        let range = out.range(0, 56)?;
        let raw = self.raw_range(&range)?;
        self.launch_on(stream, |s| top_logits::launch_score(s, raw, x, n, selected))?;
        stream.synchronize()?;
        let mut bytes = [0u8; 56];
        self.download(&out, &mut bytes)?;
        let status = u32::from_le_bytes(bytes[52..56].try_into().expect("status word"));
        if status != 0 {
            return Err(EngError::BadRequest(match status {
                1 => "row score found a NaN or positive-infinity logit".to_owned(),
                2 => "row score has fewer than two unmasked ids".to_owned(),
                3 => "row score selected token is outside the row".to_owned(),
                4 => "row score selected a masked token".to_owned(),
                other => format!("row score failed with status {other}"),
            }));
        }
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("id word"));
        let float =
            |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().expect("float word"));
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
        for (index, entry) in top.iter_mut().enumerate() {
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
        })
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn compact_row_score_matches_the_host_reference_with_masks() {
        use crate::family::scoring::score_row;
        use crate::kernels::cuda::{CudaContext, testkit};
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
        let row = testkit::upload_f32(&ctx, &values);
        let range = row.range(0, (n * 4) as u64).expect("row");
        let got = ctx.row_score(&stream, range, n, 2).expect("device score");
        let want = score_row(2, &values, n, 0, 5).expect("host score");
        assert_eq!(got.argmax, want.argmax);
        assert_eq!(got.runner_up, want.runner_up);
        assert!((f64::from(got.selected_logprob) - want.logprob).abs() < 1e-6);
        assert!((f64::from(got.entropy) - want.entropy).abs() < 1e-6);
        assert!((f64::from(got.margin) - want.margin).abs() < 1e-6);
        assert_eq!(got.top_len, want.top_logprobs.len());
        for (index, (id, logprob)) in got.top[..got.top_len].iter().enumerate() {
            assert_eq!(*id, want.top_logprobs[index].token);
            assert!((f64::from(*logprob) - want.top_logprobs[index].logprob).abs() < 1e-6);
        }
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
}
