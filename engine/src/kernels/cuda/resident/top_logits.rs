//! Compact row reduction: log-softmax over the full row with a 60-byte readback.
use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceBuffer, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::top_logits;

impl CudaContext {
    #[cfg(test)]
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
        let mut bytes = [0u8; 44];
        out.read_at(stream, 0, &mut bytes)?;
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

fn decode_row_score(bytes: &[u8; 60], n: usize) -> Result<RowScore, EngError> {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("word"));
    let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().expect("float word"));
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

impl CudaContext {
    /// Queues the compact row-score launch without allocating, copying, or synchronizing. This is
    /// the capture-legal half of [`Self::row_score`]; the caller owns the disjoint 60-byte output
    /// buffer and reads it after the stream is synchronized. It performs no readback itself.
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
        require_apart(
            &Claim::of("logits", &row, n * 4),
            &Claim::of("row score output", &out, 60),
        )?;
        let x = self.raw_range(&row)?;
        let raw = self.raw_range(&out)?;
        self.launch_on(stream, |s| top_logits::launch_score(s, raw, x, n, selected))
    }

    /// Scores one row on the device through the shared top-logits reduction. `-inf` masks are
    /// skipped; NaN, `+inf`, a masked selected token, and a row with fewer than two unmasked ids
    /// are refused. The host receives 60 bytes, never the vocabulary row.
    pub(crate) fn row_score(
        &self,
        stream: &DeviceStream,
        row: DeviceRange<'_>,
        n: usize,
        selected: u32,
    ) -> Result<RowScore, EngError> {
        let upload_started = std::time::Instant::now();
        let out = self.allocate(60)?;
        let upload_ns = upload_started.elapsed().as_nanos() as u64;
        self.row_score_into(stream, row, n, selected, &out, upload_ns)
    }

    pub(in crate::kernels::cuda) fn row_score_into(
        &self,
        stream: &DeviceStream,
        row: DeviceRange<'_>,
        n: usize,
        selected: u32,
        out: &DeviceBuffer,
        upload_ns: u64,
    ) -> Result<RowScore, EngError> {
        let launch_started = std::time::Instant::now();
        self.row_score_launch(stream, row, n, selected, out.range(0, 60)?)?;
        let launch_ns = launch_started.elapsed().as_nanos() as u64;
        self.finish_row_score_into(stream, n, out, upload_ns, launch_ns)
    }

    pub(in crate::kernels::cuda) fn finish_row_score_into(
        &self,
        stream: &DeviceStream,
        n: usize,
        out: &DeviceBuffer,
        upload_ns: u64,
        launch_ns: u64,
    ) -> Result<RowScore, EngError> {
        self.finish_row_score_into_with_xf(stream, n, None, out, upload_ns, launch_ns)
    }

    pub(in crate::kernels::cuda) fn finish_row_score_into_with_xf(
        &self,
        stream: &DeviceStream,
        n: usize,
        xf: Option<(&DeviceBuffer, usize)>,
        out: &DeviceBuffer,
        upload_ns: u64,
        launch_ns: u64,
    ) -> Result<RowScore, EngError> {
        let (bytes, sync_ns) = match xf {
            None => {
                let started = std::time::Instant::now();
                let mut bytes = [0u8; 60];
                out.read_at(stream, 0, &mut bytes)?;
                (bytes, started.elapsed().as_nanos() as u64)
            }
            Some((xf_buf, xf_offset)) => {
                self.copy_device_nonoverlapping(
                    stream,
                    xf_buf.range(xf_offset, 4)?,
                    out.range(60, 4)?,
                )?;
                let started = std::time::Instant::now();
                let mut combined = [0u8; 64];
                out.read_at(stream, 0, &mut combined)?;
                let sync_ns = started.elapsed().as_nanos() as u64;
                if u32::from_ne_bytes(combined[60..64].try_into().expect("xf flag word")) != 0 {
                    return Err(EngError::BadRequest(
                        "cuda compact head: weight matrix contains non-finite values".to_owned(),
                    ));
                }
                (combined[..60].try_into().expect("row score bytes"), sync_ns)
            }
        };
        let decode_started = std::time::Instant::now();
        let decoded = decode_row_score(&bytes, n);
        let decode_ns = decode_started.elapsed().as_nanos() as u64;
        crate::family::scoring::add_score_profile(|profile| {
            profile.rows += 1;
            profile.upload_ns += upload_ns;
            profile.launch_ns += launch_ns;
            // `read_at` combines stream wait and D2H copy in one round trip.
            profile.sync_ns += sync_ns;
            profile.decode_ns += decode_ns;
        });
        decoded
    }

    /// Maximum rows reduced in one [`Self::row_score_batch_launch`] kernel launch.
    pub(crate) const ROW_SCORE_BATCH_MAX: usize = top_logits::ROW_SCORE_BATCH_MAX;

    /// Queues a parallel multi-row compact score reduction (one CTA per row, up to
    /// [`Self::ROW_SCORE_BATCH_MAX`] rows) without allocating, copying, or synchronizing.
    ///
    /// `rows` holds `selected.len()` contiguous f32 rows spaced by `row_stride` floats
    /// (`row_stride >= n`), and `out` holds `selected.len() * 60` bytes disjoint from `rows`.
    /// Each CTA executes the exact warp reduction of [`Self::row_score_launch`], preserving
    /// bit-for-bit parity while reading selected token ids from kernel constant memory.
    pub(crate) fn row_score_batch_launch(
        &self,
        stream: &DeviceStream,
        rows: DeviceRange<'_>,
        row_stride: usize,
        n: usize,
        selected: &[u32],
        out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let count = selected.len();
        if !(2..=4_194_304).contains(&n) {
            return Err(EngError::BadRequest(
                "row score requires 2 to 4194304 logits".to_owned(),
            ));
        }
        if !(n..=4_194_304).contains(&row_stride) {
            return Err(EngError::BadRequest(
                "row score batch stride must be at least n and at most 4194304".to_owned(),
            ));
        }
        if !(1..=Self::ROW_SCORE_BATCH_MAX).contains(&count) {
            return Err(EngError::BadRequest(format!(
                "row score batch requires 1 to {} rows",
                Self::ROW_SCORE_BATCH_MAX
            )));
        }
        for &token in selected {
            if usize::try_from(token).map_or(true, |t| t >= n) {
                return Err(EngError::BadRequest(
                    "row score selected token is outside the row".to_owned(),
                ));
            }
        }
        let in_bytes = (count - 1)
            .checked_mul(row_stride)
            .and_then(|s| s.checked_add(n))
            .and_then(|e| e.checked_mul(4))
            .ok_or_else(|| {
                EngError::BadRequest("row score batch input overflows bytes".to_owned())
            })?;
        let out_bytes = count
            .checked_mul(60)
            .ok_or_else(|| EngError::BadRequest("row score batch overflows bytes".to_owned()))?;
        require_fit("logits", &rows, in_bytes, 4)?;
        require_fit("row score output", &out, out_bytes, 4)?;
        require_apart(
            &Claim::of("logits", &rows, in_bytes),
            &Claim::of("row score output", &out, out_bytes),
        )?;
        let x = self.raw_range(&rows)?;
        let raw = self.raw_range(&out)?;
        self.launch_on(stream, |s| {
            top_logits::launch_score_batch(s, raw, x, n, row_stride, selected)
        })
    }

    /// Bytes required per row in the vocab-tiled online row-score accumulator buffer.
    pub(crate) const ROW_SCORE_ACCUM_BYTES: usize = top_logits::ROW_SCORE_ACCUM_BYTES;

    /// Queues one vocab-tiled online compact score reduction over `[selected.len(), tile_n]`
    /// starting at global vocabulary column `vocab_offset`. Pass `is_first` on tile 0 and
    /// `is_last` on the final tile to write the finalized 60-byte `RowScore` records to `out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn row_score_batch_tile_launch(
        &self,
        stream: &DeviceStream,
        rows: DeviceRange<'_>,
        row_stride: usize,
        tile_n: usize,
        vocab_offset: usize,
        total_vocab: usize,
        is_first: bool,
        is_last: bool,
        selected: &[u32],
        accum: DeviceRange<'_>,
        out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let count = selected.len();
        if !(2..=4_194_304).contains(&total_vocab)
            || !(1..=total_vocab).contains(&tile_n)
            || !(tile_n..=4_194_304).contains(&row_stride)
            || !(1..=Self::ROW_SCORE_BATCH_MAX).contains(&count)
            || vocab_offset
                .checked_add(tile_n)
                .is_none_or(|end| end > total_vocab)
        {
            return Err(EngError::BadRequest(
                "row score tile parameters are out of range".to_owned(),
            ));
        }
        for &token in selected {
            if usize::try_from(token).ok().is_none_or(|t| t >= total_vocab) {
                return Err(EngError::BadRequest(
                    "row score selected token is outside total_vocab".to_owned(),
                ));
            }
        }
        let in_bytes = (count - 1)
            .checked_mul(row_stride)
            .and_then(|s| s.checked_add(tile_n))
            .and_then(|e| e.checked_mul(4))
            .ok_or_else(|| {
                EngError::BadRequest("row score batch tile input overflows bytes".to_owned())
            })?;
        let accum_bytes = count
            .checked_mul(Self::ROW_SCORE_ACCUM_BYTES)
            .ok_or_else(|| {
                EngError::BadRequest("row score batch tile accum overflows bytes".to_owned())
            })?;
        let out_bytes = count
            .checked_mul(60)
            .ok_or_else(|| EngError::BadRequest("row score batch overflows bytes".to_owned()))?;
        require_fit("logits", &rows, in_bytes, 4)?;
        require_fit("row score accum", &accum, accum_bytes, 8)?;
        require_fit("row score output", &out, out_bytes, 4)?;
        let c_in = Claim::of("logits", &rows, in_bytes);
        let c_acc = Claim::of("row score accum", &accum, accum_bytes);
        let c_out = Claim::of("row score output", &out, out_bytes);
        require_apart(&c_in, &c_acc)?;
        require_apart(&c_in, &c_out)?;
        require_apart(&c_acc, &c_out)?;
        let x = self.raw_range(&rows)?;
        let raw_acc = self.raw_range(&accum)?;
        let raw_out = self.raw_range(&out)?;
        let mut flags = 0u32;
        if is_first {
            flags |= top_logits::ROW_SCORE_TILE_FIRST;
        }
        if is_last {
            flags |= top_logits::ROW_SCORE_TILE_LAST;
        }
        self.launch_on(stream, |s| {
            top_logits::launch_score_batch_tile(
                s,
                raw_out,
                raw_acc,
                x,
                tile_n,
                row_stride,
                vocab_offset,
                total_vocab,
                flags,
                selected,
            )
        })
    }

    /// Synchronizes `stream` once and downloads `count` contiguous 60-byte [`RowScore`] records
    /// from `out` without allocating device memory.
    pub(crate) fn row_score_batch_readback_range(
        &self,
        stream: &DeviceStream,
        out: DeviceRange<'_>,
        count: usize,
        n: usize,
    ) -> Result<Vec<RowScore>, EngError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let total = count
            .checked_mul(60)
            .ok_or_else(|| EngError::BadRequest("row score batch overflows bytes".to_owned()))?;
        if out.bytes() < total {
            return Err(EngError::BadRequest(
                "row score batch output buffer is too small".to_owned(),
            ));
        }
        let checked = out.slice(0, total)?;
        let _ = self.raw_range(&checked)?;
        let mut bytes = vec![0u8; total];
        checked
            .buffer()
            .read_at(stream, checked.offset(), &mut bytes)?;
        let mut scores = Vec::with_capacity(count);
        for slot in bytes.as_chunks::<60>().0 {
            scores.push(decode_row_score(slot, n)?);
        }
        Ok(scores)
    }

    /// Synchronizes `stream` once and downloads `count` contiguous 60-byte [`RowScore`] records
    /// queued via [`Self::row_score_launch`].
    pub(crate) fn row_score_batch_readback(
        &self,
        stream: &DeviceStream,
        out: &DeviceBuffer,
        count: usize,
        n: usize,
    ) -> Result<Vec<RowScore>, EngError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let total = count
            .checked_mul(60)
            .ok_or_else(|| EngError::BadRequest("row score batch overflows bytes".to_owned()))?;
        if out.bytes() < total {
            return Err(EngError::BadRequest(
                "row score batch output buffer is too small".to_owned(),
            ));
        }
        self.row_score_batch_readback_range(stream, out.range(0, total)?, count, n)
    }
}

#[cfg(test)]
mod tests {
    use super::{RowScore, decode_row_score};
    use crate::EngError;
    use crate::family::scoring::score_row;
    use crate::kernels::cuda::{CudaContext, DeviceStream, testkit};
    use crate::test_parity::{assert_all_finite, assert_all_finite_f64, strict_max_abs_diff_f64};

    fn f32_le_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn assert_decoded_matches_host(got: RowScore, values: &[f32], selected: u32, label: &str) {
        let want = score_row(0, values, values.len(), selected, 5).expect("host score");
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
    }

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
        assert_decoded_matches_host(got, values, selected, label);
        got
    }

    #[test]
    fn row_score_batch_readback_matches_single_row_and_host() {
        if !testkit::device_present("compact row score batch qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let rows: [(&[f32], u32); 3] = [
            (&[2.0, f32::NEG_INFINITY, 1.0, 0.5, -1.0], 2),
            (&[-3.0, 4.0, 4.0, 1.5, f32::NEG_INFINITY], 1),
            (&[0.25, -0.5, 1.25, 2.5, -2.0], 3),
        ];
        let n = 5;
        let out = ctx.allocate(rows.len() * 60).expect("batch out");
        let mut bufs = Vec::with_capacity(rows.len());
        for (idx, &(vals, sel)) in rows.iter().enumerate() {
            let buf = testkit::upload_f32(&ctx, vals);
            ctx.row_score_launch(
                &stream,
                buf.range(0, n * 4).expect("row range"),
                n,
                sel,
                out.range(idx * 60, 60).expect("slot range"),
            )
            .expect("launch");
            bufs.push(buf);
        }
        let total = rows.len() * 60;
        let d2h_before = ctx
            .buffer_requests()
            .ranged_d2h
            .get(&total)
            .copied()
            .unwrap_or(0);
        let batch = ctx
            .row_score_batch_readback(&stream, &out, rows.len(), n)
            .expect("batch readback");
        assert_eq!(
            ctx.buffer_requests()
                .ranged_d2h
                .get(&total)
                .copied()
                .unwrap_or(0),
            d2h_before + 1
        );
        assert_eq!(batch.len(), rows.len());
        for (idx, (&(vals, sel), got)) in rows.iter().zip(batch).enumerate() {
            assert_decoded_matches_host(got, vals, sel, &format!("batch row {idx}"));
        }

        // Non-zero offset slice reads rows 1..3 cleanly in one 120-byte D2H transfer.
        let offset_total = 2 * 60;
        let offset_d2h_before = ctx
            .buffer_requests()
            .ranged_d2h
            .get(&offset_total)
            .copied()
            .unwrap_or(0);
        let tail = ctx
            .row_score_batch_readback_range(
                &stream,
                out.range(60, offset_total).expect("offset range"),
                2,
                n,
            )
            .expect("offset batch readback");
        assert_eq!(
            ctx.buffer_requests()
                .ranged_d2h
                .get(&offset_total)
                .copied()
                .unwrap_or(0),
            offset_d2h_before + 1
        );
        assert_eq!(tail.len(), 2);
        for (idx, (&(vals, sel), got)) in rows[1..].iter().zip(tail).enumerate() {
            assert_decoded_matches_host(got, vals, sel, &format!("offset batch row {}", idx + 1));
        }

        // Reject a buffer and stream belonging to another adapter without latching TERMINAL.
        let other = CudaContext::new().expect("foreign context");
        let foreign_stream = other.stream().expect("foreign stream");
        let foreign_out = other.allocate(60).expect("foreign out");
        let err = ctx
            .row_score_batch_readback_range(
                &foreign_stream,
                foreign_out.range(0, 60).expect("foreign range"),
                1,
                n,
            )
            .expect_err("foreign adapter must be refused");
        assert!(
            matches!(err, EngError::BadRequest(ref msg) if msg.contains("another adapter")),
            "unexpected error: {err:?}"
        );
        assert!(ctx.ensure_usable().is_ok());
        assert!(other.ensure_usable().is_ok());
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
    fn compact_row_score_matches_host_on_a_full_vocabulary_row() {
        if !testkit::device_present("compact row score full-vocabulary qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let n = 262_144usize;
        let mut values: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin() * 3.0).collect();
        values[7] = f32::NEG_INFINITY;
        values[9] = f32::NEG_INFINITY;
        values[1_000] = 9.0;
        values[2_000] = 8.0;
        values[3_000] = 8.0;
        values[4_000] = 7.0;
        values[5_000] = 6.0;
        let selected = 12_345u32;
        let got = assert_row_score_parity(&ctx, &stream, &values, selected, "full_vocabulary");
        assert_eq!(got.top_len, 5);
        assert_eq!(
            got.top.map(|entry| entry.0),
            [1_000, 2_000, 3_000, 4_000, 5_000]
        );
    }

    #[test]
    fn compact_row_score_refuses_unsupported_geometries() {
        if !testkit::device_present("compact row score geometry qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let one = testkit::upload_f32(&ctx, &[1.0]);
        assert!(
            ctx.row_score(&stream, one.range(0, 4).expect("one"), 1, 0)
                .is_err()
        );
        let four = testkit::upload_f32(&ctx, &[1.0, 2.0, 3.0, 4.0]);
        let range = four.range(0, 16).expect("four");
        assert!(ctx.row_score(&stream, range, 0, 0).is_err());
        assert!(
            ctx.row_score(&stream, range, 4_194_305, 0).is_err(),
            "rows above the documented maximum must be refused before launch"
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
    fn compact_row_score_launch_refuses_overlapping_or_short_output() {
        if !testkit::device_present("compact row score launch validation") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let shared = testkit::upload_filled(&ctx, 0, 128);

        // Identical-prefix overlap must fail closed with BadRequest before native launch.
        let out_range = shared.range(0, 60).expect("shared out");
        let same_prefix_row = shared.range(0, 16).expect("shared row");
        let err = ctx
            .row_score_launch(&stream, same_prefix_row, 4, 0, out_range)
            .unwrap_err();
        assert!(
            matches!(err, EngError::BadRequest(_)),
            "same-prefix overlap must return BadRequest: {err:?}"
        );
        assert!(
            err.describe().contains("overlap"),
            "same-prefix overlap message: {err:?}"
        );

        // Partial overlap ([48..64] vs [0..60]) must also fail closed with BadRequest.
        let partial_row = shared.range(48, 16).expect("partial row");
        let err = ctx
            .row_score_launch(&stream, partial_row, 4, 0, out_range)
            .unwrap_err();
        assert!(
            matches!(err, EngError::BadRequest(_)),
            "partial overlap must return BadRequest: {err:?}"
        );
        assert!(
            err.describe().contains("overlap"),
            "partial overlap message: {err:?}"
        );

        // Short output (< 60 bytes) on a disjoint buffer must fail closed with BadRequest.
        let short_buf = testkit::upload_filled(&ctx, 0, 60);
        let short_out = short_buf.range(0, 56).expect("short out");
        let err = ctx
            .row_score_launch(&stream, same_prefix_row, 4, 0, short_out)
            .unwrap_err();
        assert!(
            matches!(err, EngError::BadRequest(_)),
            "short output must return BadRequest: {err:?}"
        );
        assert!(
            err.describe().contains("60"),
            "short output message: {err:?}"
        );

        // Adjacent non-overlapping slices in the same buffer succeed, proving rejections stay
        // non-terminal and unused top slot 4 is zeroed on device.
        let values = [1.0_f32, 2.0, 0.0, -1.0];
        ctx.upload_at(&shared, 0, &[0xFFu8; 60])
            .expect("poison out");
        ctx.upload_at(&shared, 60, &f32_le_bytes(&values))
            .expect("write adjacent row");
        let adjacent_row = shared.range(60, 16).expect("adjacent row");
        ctx.row_score_launch(&stream, adjacent_row, 4, 1, out_range)
            .expect("adjacent non-overlapping launch");
        stream.synchronize().expect("adjacent drain");
        let mut bytes = [0u8; 60];
        ctx.download(&shared, &mut bytes).expect("download");
        assert_eq!(
            u32::from_le_bytes(bytes[56..60].try_into().expect("status")),
            0
        );
        assert_eq!(&bytes[16..20], &[0u8; 4], "unused id[4] must be zeroed");
        assert_eq!(&bytes[36..40], &[0u8; 4], "unused lp[4] must be zeroed");
        let got = decode_row_score(&bytes, 4).expect("decode adjacent score");
        assert_decoded_matches_host(got, &values, 1, "adjacent_non_overlapping");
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
        let out = testkit::upload_filled(&ctx, 0xFF, 60);
        ctx.row_score_launch(
            &stream,
            row.range(0, n * 4).expect("row"),
            n,
            2,
            out.range(0, 60).expect("out"),
        )
        .expect("extreme launch");
        stream.synchronize().expect("extreme drain");
        let mut bytes = [0u8; 60];
        ctx.download(&out, &mut bytes).expect("extreme read");
        assert_eq!(
            u32::from_le_bytes(bytes[56..60].try_into().expect("status")),
            0,
            "extreme row must succeed with status == 0"
        );
        let got = decode_row_score(&bytes, n).expect("device score");

        // Independent analytical expectations for two tied 1e30 maxima (indices 0 and 3),
        // four zeros (indices 1, 5, 6, 7), and two -1e30 entries (indices 2, 4) with selected=2.
        let ln2 = std::f64::consts::LN_2;
        let max_f64 = f64::from(1.0e30_f32);
        let sel_f64 = f64::from(-1.0e30_f32);
        let analytical_selected = (sel_f64 - max_f64) - ln2;
        let analytical_margin = max_f64 - sel_f64;
        let analytical_zero_lp = (0.0_f64 - max_f64) - ln2;

        assert_eq!(got.argmax, 0, "analytical argmax");
        assert_eq!(got.runner_up, 3, "analytical runner_up");
        assert_eq!(got.top_len, 5, "analytical top_len");
        assert_eq!(
            got.top.map(|(id, _)| id),
            [0, 3, 1, 5, 6],
            "analytical top ids"
        );
        assert!(
            got.selected_logprob.is_finite() && got.entropy.is_finite() && got.margin.is_finite(),
            "extreme summary values must be finite: {got:?}"
        );
        assert!(
            (f64::from(got.entropy) - ln2).abs() < 1e-6,
            "analytical entropy: got {} want {ln2}",
            got.entropy
        );
        assert!(
            (f64::from(got.selected_logprob) - analytical_selected).abs()
                / analytical_selected.abs()
                < 1e-6,
            "analytical selected_logprob: got {} want {analytical_selected}",
            got.selected_logprob
        );
        assert!(
            (f64::from(got.margin) - analytical_margin).abs() / analytical_margin.abs() < 1e-6,
            "analytical margin: got {} want {analytical_margin}",
            got.margin
        );
        for (slot, &(id, lp)) in got.top.iter().enumerate() {
            assert!(lp.is_finite(), "top[{slot}] (id={id}) must be finite");
            if slot < 2 {
                assert!(
                    (f64::from(lp) + ln2).abs() < 1e-6,
                    "analytical top[{slot}] logprob: got {lp} want {}",
                    -ln2
                );
            } else {
                assert!(
                    (f64::from(lp) - analytical_zero_lp).abs() / analytical_zero_lp.abs() < 1e-6,
                    "analytical top[{slot}] logprob: got {lp} want {analytical_zero_lp}"
                );
            }
        }

        // Cross-check against the host reference as well.
        let want = score_row(0, &values, n, 2, 5).expect("host score");
        assert_eq!(got.argmax, want.argmax);
        assert_eq!(got.runner_up, want.runner_up);
        assert_eq!(got.top_len, want.top_logprobs.len());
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
        for (index, &(id, lp)) in got.top.iter().enumerate() {
            let host = &want.top_logprobs[index];
            assert_eq!(id, host.token, "host top id[{index}]");
            let scale = host.logprob.abs().max(1.0);
            assert!(
                (f64::from(lp) - host.logprob).abs() / scale < 1e-6,
                "host top lp[{index}]: got {lp} want {}",
                host.logprob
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
        let warm_values = [2.0_f32, f32::NEG_INFINITY, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0];
        let n = warm_values.len();
        let row = testkit::upload_f32(&ctx, &warm_values);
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

        // Three distinct mutated inputs for the captured (n = 8, selected = 2) graph, including
        // < 5 unmasked tokens so unused output slots are proven deterministically zeroed after
        // poisoning `out` with 0xFF before every replay.
        struct GraphReplayCase<'a> {
            label: &'a str,
            values: [f32; 8],
            argmax: u32,
            runner_up: u32,
            top_ids: &'a [u32],
            selected_logprob: f64,
            entropy: f64,
            margin: f64,
        }

        let seven_log_norm = (0u32..=6).map(|d| (-f64::from(d)).exp()).sum::<f64>().ln();
        let seven_entropy: f64 = (0u32..=6)
            .map(|d| {
                let lp = -f64::from(d) - seven_log_norm;
                -lp.exp() * lp
            })
            .sum();
        let two_log_norm = (1.0_f64 + (-2.0_f64).exp()).ln();
        let two_p_max = (-two_log_norm).exp();
        let two_p_sel = (-2.0_f64 - two_log_norm).exp();
        let two_entropy = -(two_p_max * (-two_log_norm) + two_p_sel * (-2.0_f64 - two_log_norm));

        let cases = [
            GraphReplayCase {
                label: "seven_unmasked",
                values: [2.0, f32::NEG_INFINITY, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0],
                argmax: 0,
                runner_up: 2,
                top_ids: &[0, 2, 3, 4, 5],
                selected_logprob: -1.0 - seven_log_norm,
                entropy: seven_entropy,
                margin: 1.0,
            },
            GraphReplayCase {
                label: "three_unmasked_tied",
                values: [
                    f32::NEG_INFINITY,
                    0.0,
                    0.0,
                    f32::NEG_INFINITY,
                    0.0,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                ],
                argmax: 1,
                runner_up: 2,
                top_ids: &[1, 2, 4],
                selected_logprob: -3.0_f64.ln(),
                entropy: 3.0_f64.ln(),
                margin: 0.0,
            },
            GraphReplayCase {
                label: "two_unmasked_asymmetric",
                values: [
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    1.0,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    3.0,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                ],
                argmax: 5,
                runner_up: 2,
                top_ids: &[5, 2],
                selected_logprob: -2.0 - two_log_norm,
                entropy: two_entropy,
                margin: 2.0,
            },
        ];

        for case in cases {
            let label = case.label;
            ctx.upload_at(&row, 0, &f32_le_bytes(&case.values))
                .expect("mutate row");
            ctx.upload_at(&out, 0, &[0xFFu8; 60]).expect("poison out");
            graph.launch(&stream).expect("replay");
            stream.synchronize().expect("replay drain");
            let mut bytes = [0u8; 60];
            ctx.download(&out, &mut bytes).expect("read");
            assert_eq!(
                u32::from_le_bytes(bytes[56..60].try_into().expect("status")),
                0,
                "{label}: status"
            );
            let got = decode_row_score(&bytes, n).expect("decode replayed score");
            assert_eq!(got.top_len, case.top_ids.len(), "{label}: top_len");
            for slot in got.top_len..5 {
                assert_eq!(
                    &bytes[slot * 4..slot * 4 + 4],
                    &[0u8; 4],
                    "{label}: unused device id[{slot}] must be deterministically zeroed"
                );
                assert_eq!(
                    &bytes[20 + slot * 4..24 + slot * 4],
                    &[0u8; 4],
                    "{label}: unused device lp[{slot}] must be deterministically zeroed"
                );
            }
            assert_eq!(got.argmax, case.argmax, "{label}: analytical argmax");
            assert_eq!(
                got.runner_up, case.runner_up,
                "{label}: analytical runner_up"
            );
            for (slot, &expected_id) in case.top_ids.iter().enumerate() {
                assert_eq!(
                    got.top[slot].0, expected_id,
                    "{label}: analytical top id[{slot}]"
                );
            }
            assert!(
                (f64::from(got.selected_logprob) - case.selected_logprob).abs() < 1e-6,
                "{label}: analytical selected_logprob got {} want {}",
                got.selected_logprob,
                case.selected_logprob
            );
            assert!(
                (f64::from(got.entropy) - case.entropy).abs() < 1e-6,
                "{label}: analytical entropy got {} want {}",
                got.entropy,
                case.entropy
            );
            assert!(
                (f64::from(got.margin) - case.margin).abs() < 1e-6,
                "{label}: analytical margin got {} want {}",
                got.margin,
                case.margin
            );
            assert_decoded_matches_host(got, &case.values, 2, label);
        }
    }

    #[test]
    fn row_score_batch_kernel_matches_single_row_with_stride_and_offset() {
        if !testkit::device_present("compact row score multi-row batch kernel qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let n = 8usize;
        let row_stride = 12usize; // padded stride > n; tail values carry NaN to prove stride ignores > n
        let count = 16usize;
        let mut flat = Vec::with_capacity(count * row_stride);
        let mut rows_vec = Vec::with_capacity(count);
        let mut selected = Vec::with_capacity(count);
        for r in 0..count {
            let mut vals = [0.0f32; 8];
            for (c, slot) in vals.iter_mut().enumerate() {
                *slot = ((r as f32) * 0.37 - (c as f32) * 0.29).sin() * 4.0;
            }
            if r % 3 == 0 {
                vals[1] = f32::NEG_INFINITY;
                vals[5] = f32::NEG_INFINITY;
            }
            if r % 4 == 1 {
                vals[2] = 5.0;
                vals[6] = 5.0; // tie: lower id 2 must win
            }
            let sel = if r % 3 == 0 { 3u32 } else { (r % n) as u32 };
            flat.extend_from_slice(&vals);
            flat.extend_from_slice(&[f32::NAN; 4]);
            rows_vec.push(vals);
            selected.push(sel);
        }
        let in_buf = testkit::upload_f32(&ctx, &flat);
        // Place output at a non-zero offset (256 B) to exercise download_range + slice offset.
        let out_buf = testkit::upload_filled(&ctx, 0xFF, 256 + count * 60);
        let out_range = out_buf.range(256, count * 60).expect("out range");
        ctx.row_score_batch_launch(
            &stream,
            in_buf.range(0, flat.len() * 4).expect("in range"),
            row_stride,
            n,
            &selected,
            out_range,
        )
        .expect("batch launch");
        let batch = ctx
            .row_score_batch_readback_range(&stream, out_range, count, n)
            .expect("batch readback");
        assert_eq!(batch.len(), count);
        for (r, ((vals, &sel), got)) in rows_vec.iter().zip(selected.iter()).zip(batch).enumerate()
        {
            let single = assert_row_score_parity(&ctx, &stream, vals, sel, &format!("single[{r}]"));
            assert_eq!(
                got, single,
                "row {r}: batch kernel must be bit-identical to single-row kernel"
            );
        }
    }

    #[test]
    fn row_score_batch_kernel_refuses_overlap_short_output_and_bad_middle_row() {
        if !testkit::device_present("compact row score multi-row batch refusal qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let shared = testkit::upload_filled(&ctx, 0, 512);
        let rows = shared.range(0, 64).expect("rows");
        // 2 rows * 4 floats * 4 B = 32 B ([0..32)); [16..136) partially overlaps.
        let overlap_out = shared.range(16, 120).expect("overlap");
        assert!(
            ctx.row_score_batch_launch(&stream, rows, 4, 4, &[0, 1], overlap_out)
                .is_err(),
            "overlapping input and output must be refused"
        );
        let short_out = shared.range(128, 116).expect("short");
        assert!(
            ctx.row_score_batch_launch(&stream, rows, 4, 4, &[0, 1], short_out)
                .is_err(),
            "short output must be refused"
        );
        assert!(
            ctx.row_score_batch_launch(
                &stream,
                rows,
                4,
                4,
                &[0, 4],
                shared.range(128, 120).unwrap()
            )
            .is_err(),
            "out-of-range selected token must be refused"
        );
        // Middle row carries NaN: readback must report status != 0 error.
        let bad_rows: [f32; 12] = [
            1.0,
            2.0,
            0.0,
            -1.0, // row 0 valid
            1.0,
            f32::NAN,
            0.0,
            -1.0, // row 1 NaN
            1.0,
            2.0,
            3.0,
            4.0, // row 2 valid
        ];
        let in_buf = testkit::upload_f32(&ctx, &bad_rows);
        let out_buf = testkit::upload_filled(&ctx, 0, 3 * 60);
        ctx.row_score_batch_launch(
            &stream,
            in_buf.range(0, 48).expect("in"),
            4,
            4,
            &[0, 0, 0],
            out_buf.range(0, 180).expect("out"),
        )
        .expect("launch bad middle row");
        let err = ctx
            .row_score_batch_readback_range(&stream, out_buf.range(0, 180).expect("out"), 3, 4)
            .unwrap_err();
        assert!(
            err.describe().contains("NaN"),
            "middle-row NaN must surface error: {err:?}"
        );
    }

    #[test]
    fn row_score_batch_tile_matches_untiled_across_splits_and_surfaces_errors() {
        if !testkit::device_present("vocab-tiled compact row score kernel qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let vocab = 523usize; // intentionally not a power of two or multiple of tile size
        let count = 12usize;
        let mut flat = Vec::with_capacity(count * vocab);
        let mut selected = Vec::with_capacity(count);
        for r in 0..count {
            for c in 0..vocab {
                let mut v =
                    ((r as f32) * 0.43 + (c as f32) * 0.17).sin() * 5.0 - ((c % 19) as f32) * 0.2;
                if r == 2 && (c == 10 || c == 310) {
                    v = 9.25; // cross-tile tie: lower global id 10 must win
                }
                if r == 5 && c % 3 == 0 {
                    v = f32::NEG_INFINITY;
                }
                flat.push(v);
            }
            let sel = match r {
                0 => 0u32,
                1 => (vocab - 1) as u32,
                2 => 310u32,
                5 => 1u32,
                _ => ((r * 47 + 13) % vocab) as u32,
            };
            selected.push(sel);
        }
        let full_in = testkit::upload_f32(&ctx, &flat);
        let ref_out = testkit::upload_filled(&ctx, 0, count * 60);
        ctx.row_score_batch_launch(
            &stream,
            full_in.range(0, flat.len() * 4).expect("full in"),
            vocab,
            vocab,
            &selected,
            ref_out.range(0, count * 60).expect("ref out"),
        )
        .expect("untiled launch");
        let want = ctx
            .row_score_batch_readback_range(
                &stream,
                ref_out.range(0, count * 60).unwrap(),
                count,
                vocab,
            )
            .expect("untiled readback");

        for tile_w in [vocab, 256usize, 64usize, 37usize] {
            let accum_buf =
                testkit::upload_filled(&ctx, 0xAA, count * CudaContext::ROW_SCORE_ACCUM_BYTES);
            let out_buf = testkit::upload_filled(&ctx, 0xFF, count * 60);
            let accum_range = accum_buf
                .range(0, count * CudaContext::ROW_SCORE_ACCUM_BYTES)
                .unwrap();
            let out_range = out_buf.range(0, count * 60).unwrap();
            let mut v0 = 0usize;
            while v0 < vocab {
                let v_take = tile_w.min(vocab - v0);
                let mut tile_vals = Vec::with_capacity(count * v_take);
                for r in 0..count {
                    tile_vals.extend_from_slice(&flat[r * vocab + v0..r * vocab + v0 + v_take]);
                }
                let tile_in = testkit::upload_f32(&ctx, &tile_vals);
                ctx.row_score_batch_tile_launch(
                    &stream,
                    tile_in.range(0, tile_vals.len() * 4).unwrap(),
                    v_take,
                    v_take,
                    v0,
                    vocab,
                    v0 == 0,
                    v0 + v_take == vocab,
                    &selected,
                    accum_range,
                    out_range,
                )
                .expect("tile launch");
                v0 += v_take;
            }
            let got = ctx
                .row_score_batch_readback_range(&stream, out_range, count, vocab)
                .expect("tiled readback");
            for r in 0..count {
                assert_eq!(
                    got[r].argmax, want[r].argmax,
                    "tile_w={tile_w} row={r} argmax"
                );
                assert_eq!(
                    got[r].runner_up, want[r].runner_up,
                    "tile_w={tile_w} row={r} runner_up"
                );
                assert_eq!(got[r].top_len, want[r].top_len);
                for k in 0..want[r].top_len {
                    assert_eq!(
                        got[r].top[k].0, want[r].top[k].0,
                        "tile_w={tile_w} row={r} top[{k}] id"
                    );
                    assert!(
                        (got[r].top[k].1 - want[r].top[k].1).abs() < 1e-6,
                        "tile_w={tile_w} row={r} top[{k}] lp"
                    );
                }
                assert!((got[r].selected_logprob - want[r].selected_logprob).abs() < 1e-6);
                assert!((got[r].entropy - want[r].entropy).abs() < 1e-6);
                assert!((got[r].margin - want[r].margin).abs() < 1e-6);
            }
        }

        // NaN in a middle tile must stick across subsequent clean tiles and surface on readback.
        let accum_buf = testkit::upload_filled(&ctx, 0, 2 * CudaContext::ROW_SCORE_ACCUM_BYTES);
        let out_buf = testkit::upload_filled(&ctx, 0, 2 * 60);
        let t0 = testkit::upload_f32(&ctx, &[1.0, 2.0, 3.0, 4.0]);
        let t1 = testkit::upload_f32(&ctx, &[1.0, 2.0, f32::NAN, 4.0]);
        let t2 = testkit::upload_f32(&ctx, &[0.5, 1.5, 2.5, 3.5]);
        for (idx, buf) in [t0, t1, t2].iter().enumerate() {
            ctx.row_score_batch_tile_launch(
                &stream,
                buf.range(0, 16).unwrap(),
                2,
                2,
                idx * 2,
                6,
                idx == 0,
                idx == 2,
                &[0, 5],
                accum_buf
                    .range(0, 2 * CudaContext::ROW_SCORE_ACCUM_BYTES)
                    .unwrap(),
                out_buf.range(0, 120).unwrap(),
            )
            .expect("nan tile launch");
        }
        let err = ctx
            .row_score_batch_readback_range(&stream, out_buf.range(0, 120).unwrap(), 2, 6)
            .unwrap_err();
        assert!(
            err.describe().contains("NaN"),
            "expected NaN error: {err:?}"
        );
    }

    #[test]
    fn compact_row_score_matches_host_on_adversarial_bimodal_and_cutoff() {
        if !testkit::device_present("row score double-float adversarial parity") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        // Bimodal worst-case for exp() relative error: 2 entries at 0.0 and 248,315 entries at
        // -ln(124,160), plus cutoff-boundary entries (-39.9, -40.0, -40.1) placed on tid=0
        // (multiples of 256) so row_score_scan_row exercises its cutoff-skip branch.
        let n = 248_320usize;
        let tail_val = -(124_160.0_f64.ln()) as f32;
        let mut bimodal = vec![tail_val; n];
        bimodal[0] = 0.0;
        bimodal[256] = -39.9;
        bimodal[512] = -40.0;
        bimodal[768] = -40.1;
        bimodal[n / 2] = 0.0;
        let got_bi = assert_row_score_parity(&ctx, &stream, &bimodal, 256, "bimodal_248k");
        // Place rising-max entries on tid=0 (stride 256) so the same lane exercises DF rescale
        // and rising-max cutoff reset at 41.0 (not just combine_stats).
        let seq = [-45.0_f32, -40.0, -39.9, -10.0, -0.5, 0.0, 1.0, 41.0, 41.25];
        let mut rising = vec![f32::NEG_INFINITY; seq.len() * 256];
        for (k, &v) in seq.iter().enumerate() {
            rising[k * 256] = v;
        }
        assert_row_score_parity(&ctx, &stream, &rising, 7 * 256, "rising_cutoff_reset");
        // Verify near-FLT_MAX overflow/skip and tie handling on tid=0 using relative tolerance
        // since f32 summary rounding at 1e38 exceeds 1e-6 absolute difference against f64.
        let extreme_seq = [1.0e38_f32, -1.0e38, 1.0e38];
        let mut extreme = vec![f32::NEG_INFINITY; extreme_seq.len() * 256];
        for (k, &v) in extreme_seq.iter().enumerate() {
            extreme[k * 256] = v;
        }
        let ex_dev = testkit::upload_f32(&ctx, &extreme);
        let got_ex = ctx
            .row_score(
                &stream,
                ex_dev.range(0, extreme.len() * 4).unwrap(),
                extreme.len(),
                256,
            )
            .expect("near_flt_max row_score");
        let ln2 = std::f64::consts::LN_2;
        let max_f64 = f64::from(1.0e38_f32);
        let sel_f64 = f64::from(-1.0e38_f32);
        let analytical_sel = (sel_f64 - max_f64) - ln2;
        let analytical_margin = max_f64 - sel_f64;
        assert_eq!(got_ex.argmax, 0);
        assert_eq!(got_ex.runner_up, 512);
        assert!((f64::from(got_ex.entropy) - ln2).abs() < 1e-6);
        assert!(
            (f64::from(got_ex.selected_logprob) - analytical_sel).abs() / analytical_sel.abs()
                < 1e-6
        );
        assert!(
            (f64::from(got_ex.margin) - analytical_margin).abs() / analytical_margin.abs() < 1e-6
        );
        // Confirm row_score_batch_launch matches single-row exactly on the bimodal row.
        let dev = testkit::upload_f32(&ctx, &bimodal);
        let out = testkit::upload_filled(&ctx, 0, 60);
        ctx.row_score_batch_launch(
            &stream,
            dev.range(0, n * 4).expect("bimodal"),
            n,
            n,
            &[256],
            out.range(0, 60).expect("out"),
        )
        .expect("batch bimodal launch");
        let batch = ctx
            .row_score_batch_readback_range(&stream, out.range(0, 60).unwrap(), 1, n)
            .expect("batch bimodal readback");
        assert_eq!(batch[0], got_bi);
    }

    #[test]
    #[ignore = "microbenchmark"]
    fn row_score_batch_microbenchmark() {
        if !testkit::device_present("row score microbenchmark") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let n = 248_320usize;
        let max_b = 64usize;
        let mut flat = vec![0.0f32; max_b * n];
        for (i, v) in flat.iter_mut().enumerate() {
            *v = ((i as f32) * 0.013_13).sin() * 8.0 - ((i % 29) as f32) * 0.15;
        }
        let selected: Vec<u32> = (0..max_b).map(|r| ((r * 997 + 17) % n) as u32).collect();
        let dev = testkit::upload_f32(&ctx, &flat);
        let out = testkit::upload_filled(&ctx, 0, max_b * 60);
        let t_host = std::time::Instant::now();
        let _ = score_row(0, &flat[..n], n, selected[0], 5).expect("host score");
        let host_us = t_host.elapsed().as_secs_f64() * 1e6;
        for b in [1usize, 32, 64] {
            let in_bytes = b * n * 4;
            let out_bytes = b * 60;
            for _ in 0..5 {
                ctx.row_score_batch_launch(
                    &stream,
                    dev.range(0, in_bytes).unwrap(),
                    n,
                    n,
                    &selected[..b],
                    out.range(0, out_bytes).unwrap(),
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let iters = 50usize;
            let started = std::time::Instant::now();
            for _ in 0..iters {
                ctx.row_score_batch_launch(
                    &stream,
                    dev.range(0, in_bytes).unwrap(),
                    n,
                    n,
                    &selected[..b],
                    out.range(0, out_bytes).unwrap(),
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let total_us = started.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "row_score_batch b={b} n={n} total_us={total_us:.2} per_row_us={:.2} host_1row_us={host_us:.2}",
                total_us / b as f64
            );
        }
    }
}
