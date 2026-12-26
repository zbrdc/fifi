//! Standalone parity path for two attention ranks. Only plain, dense blocks:
//! no managed grants, graph replay, routed experts, pooled or dormant sessions.
use super::*;
use crate::family::step::recipe::{Site, Walk};
use crate::family::step::{spec_host::read_f32_rows, walk};
use crate::kernels::cuda::peer_ring::{PeerRing, RingMode};

pub(crate) struct MixerTrace {
    pub(crate) partials: [Vec<f32>; 2],
    pub(crate) merged: [Vec<f32>; 2],
}

fn check_words(words: [u32; 2]) -> Result<(), EngError> {
    if words != [0, 0] {
        return Err(EngError::ModelOutput(format!(
            "attention rank faults: {words:?}"
        )));
    }
    Ok(())
}

impl LoopStep<'_> {
    pub(crate) fn rank_status(&self) -> Result<u32, EngError> {
        let mut word = [0; 4];
        self.params
            .read_at(&self.stream, OFFSET_STATUS, &mut word)?;
        Ok(u32::from_le_bytes(word))
    }

    /// Use the steps' own leases and streams. No third context, host reduction
    /// or second stream to fence. Snapshots synchronize only for parity checks.
    pub(crate) fn decode_pair_traced(
        ranks: &mut [Self; 2],
        ring: &PeerRing,
        row: &[f32],
        pos: usize,
    ) -> Result<Vec<MixerTrace>, EngError> {
        let h = row.len();
        for step in ranks.iter() {
            if step.shape.hidden != h
                || !step.dq
                || step.q8_kv
                || step.dormant.is_some()
                || step.active_cow.is_some()
                || !step.layers.iter().all(|l| {
                    matches!(l.site, Site::Plain)
                        && matches!(l.mixer, Mixer::Attend { .. })
                        && matches!(l.forward, Forward::Dense(_))
                })
            {
                return Err(EngError::BadRequest(
                    "paired parity needs plain dense attention with exact F16 KV".into(),
                ));
            }
            ensure_rows(pos, 1, step.cache_rows)?;
        }
        let embed = le_f32(row);
        for step in ranks.iter_mut() {
            step.ensure_cow_writable(pos, pos + 1)?;
            // Feed initializes both status words to zero. Attention and the
            // ring OR their faults into the same word; any bit fails the row.
            step.feed(&embed, 1, pos)?;
        }
        let [a, b] = &*ranks;
        let mut trace = Vec::new();
        walk::paired_attention([&mut Walk(a), &mut Walk(b)], 1, pos, |_| {
            let snap = |s: &Self| read_f32_rows(&s.stream, &s.rows.core.mix_out, h);
            let partials = [snap(a)?, snap(b)?];
            let rows = [
                a.rows.core.mix_out.range(0, h * F32)?,
                b.rows.core.mix_out.range(0, h * F32)?,
            ];
            let statuses = [a.params_word(OFFSET_STATUS)?, b.params_word(OFFSET_STATUS)?];
            ring.exchange_sum(
                &[a.context(), b.context()],
                &[&a.stream, &b.stream],
                &rows,
                &rows,
                &statuses,
                h,
                RingMode::F32,
            )?;
            // A timeout may leave stale output. Read both words before either residual.
            check_words([a.rank_status()?, b.rank_status()?])?;
            trace.push(MixerTrace {
                partials,
                merged: [snap(a)?, snap(b)?],
            });
            Ok(())
        })?;
        a.head_of_row(0)?;
        b.head_of_row(0)?;
        check_words([a.rank_status()?, b.rank_status()?])?;
        Ok(trace)
    }
}

#[test]
fn either_rank_fault_invalidates_the_reduction() {
    check_words([0, 0]).unwrap();
    for words in [[1, 0], [0, 1], [0, u32::MAX], [2, 2]] {
        assert!(check_words(words).is_err());
    }
}
