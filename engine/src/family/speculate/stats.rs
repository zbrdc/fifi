//! Counters of the speculation of one engine, printed once when the engine ends.

/// Why a step ran one row although speculation was on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StandDown {
    /// The draft source had nothing to offer.
    NoDraft,
    /// The output limit or the cache left no room for a draft.
    NoRoom,
    /// Consecutive weak windows exhausted the generation's draft budget.
    Adaptive,
}

/// What the windows of an engine did, including per-draft-position acceptance telemetry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SpecStats {
    pub(crate) windows: u64,
    rows_fed: u64,
    pub(crate) drafted: u64,
    pub(crate) accepted: u64,
    pub(crate) emitted: u64,
    stand_down: [u64; 3],
    /// Drafts verified at each 0-based draft position (`0..k`).
    position_offered: Vec<u64>,
    /// Drafts accepted (survived prefix match) at each 0-based draft position (`0..k`).
    position_accepted: Vec<u64>,
}

impl SpecStats {
    /// A window of `rows` rows (the pending token included) that emitted `emitted` tokens.
    pub(crate) fn window(&mut self, rows: usize, emitted: usize) {
        let drafts = rows.saturating_sub(1);
        let accepted = emitted.saturating_sub(1).min(drafts);
        self.windows += 1;
        self.rows_fed += rows as u64;
        self.drafted += drafts as u64;
        self.accepted += accepted as u64;
        self.emitted += emitted as u64;
        if drafts > self.position_offered.len() {
            self.position_offered.resize(drafts, 0);
            self.position_accepted.resize(drafts, 0);
        }
        for pos in 0..drafts {
            self.position_offered[pos] += 1;
            if pos < accepted {
                self.position_accepted[pos] += 1;
            }
        }
    }

    /// Per-position `(position_index, offered, accepted, survival_rate)` over all draft positions
    /// observed. Useful for diagnosing tail-position rejection drop-off (HSM / DFlash2 / Floodgates).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "diagnostic telemetry surfaced by acceptance probes"
        )
    )]
    pub(crate) fn position_acceptance_rates(&self) -> Vec<(usize, u64, u64, f64)> {
        self.position_offered
            .iter()
            .zip(&self.position_accepted)
            .enumerate()
            .map(|(pos, (&off, &acc))| {
                let rate = if off > 0 {
                    acc as f64 / off as f64
                } else {
                    0.0
                };
                (pos, off, acc, rate)
            })
            .collect()
    }

    /// Mean accepted drafts per verify window (`accepted / windows`), or `None` before any window.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "diagnostic telemetry surfaced by acceptance probes"
        )
    )]
    pub(crate) fn mean_accepted_drafts(&self) -> Option<f64> {
        (self.windows > 0).then(|| self.accepted as f64 / self.windows as f64)
    }

    /// Compact summary of per-position survival rates (`p0=0.900,p1=0.750,...`).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "diagnostic telemetry surfaced by acceptance probes"
        )
    )]
    pub(crate) fn position_summary(&self) -> String {
        self.position_acceptance_rates()
            .into_iter()
            .map(|(pos, _, _, rate)| format!("p{pos}={rate:.3}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// A one-row step that speculation left alone.
    pub(crate) fn stand_down(&mut self, why: StandDown) {
        self.stand_down[why as usize] += 1;
        self.emitted += 1;
    }

    /// True once a window or a stand-down was counted.
    pub(crate) fn used(&self) -> bool {
        self.windows > 0 || self.stand_down.iter().any(|&count| count > 0)
    }

    /// Drafts accepted per draft verified, or `None` before any draft ran.
    pub(crate) fn acceptance(&self) -> Option<f64> {
        (self.drafted > 0).then(|| self.accepted as f64 / self.drafted as f64)
    }

    /// Tokens emitted per model step, windows and one-row steps alike.
    pub(crate) fn tokens_per_step(&self) -> Option<f64> {
        let steps = self.windows + self.stand_down.iter().sum::<u64>();
        (steps > 0).then(|| self.emitted as f64 / steps as f64)
    }

    /// The teardown line.
    pub(crate) fn line(&self) -> String {
        let mut line = format!(
            "spec: windows={} rows_fed={} drafted={} accepted={} emitted={} \
             stand_down_no_draft={} stand_down_no_room={} \
             acceptance={} tokens_per_step={}",
            self.windows,
            self.rows_fed,
            self.drafted,
            self.accepted,
            self.emitted,
            self.stand_down[StandDown::NoDraft as usize],
            self.stand_down[StandDown::NoRoom as usize],
            self.acceptance()
                .map_or("-".to_owned(), |a| format!("{a:.3}")),
            self.tokens_per_step()
                .map_or("-".to_owned(), |t| format!("{t:.3}")),
        );
        let adaptive = self.stand_down[StandDown::Adaptive as usize];
        if adaptive > 0 {
            use std::fmt::Write;
            let _ = write!(line, " stand_down_adaptive={adaptive}");
        }
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_count_rows_drafts_and_accepts() {
        let mut stats = SpecStats::default();
        stats.window(4, 4);
        stats.window(3, 1);
        assert_eq!(
            (
                stats.windows,
                stats.rows_fed,
                stats.drafted,
                stats.accepted,
                stats.emitted
            ),
            (2, 7, 5, 3, 5)
        );
        assert_eq!(stats.acceptance(), Some(0.6));
        assert_eq!(stats.tokens_per_step(), Some(2.5));
    }

    #[test]
    fn a_stand_down_is_a_one_token_step_under_its_reason() {
        let mut stats = SpecStats::default();
        stats.stand_down(StandDown::NoDraft);
        stats.stand_down(StandDown::NoDraft);
        stats.stand_down(StandDown::NoRoom);
        assert_eq!(stats.stand_down, [2, 1, 0]);
        assert_eq!(stats.tokens_per_step(), Some(1.0));
        assert_eq!(stats.acceptance(), None);
    }

    #[test]
    fn the_line_names_every_counter() {
        let mut stats = SpecStats::default();
        assert!(stats.line().contains("acceptance=- tokens_per_step=-"));
        stats.window(2, 2);
        let line = stats.line();
        for key in [
            "windows=1",
            "rows_fed=2",
            "drafted=1",
            "accepted=1",
            "emitted=2",
            "acceptance=1.000",
        ] {
            assert!(line.contains(key), "{key} in {line}");
        }
    }

    #[test]
    fn per_position_acceptance_tracks_tail_dropoff() {
        let mut stats = SpecStats::default();
        assert_eq!(stats.mean_accepted_drafts(), None);
        assert!(stats.position_acceptance_rates().is_empty());
        assert_eq!(stats.position_summary(), "");

        // Window 1: 4 drafts, 3 accepted -> positions 0,1,2 survive, position 3 rejected.
        stats.window(5, 4);
        // Window 2: 4 drafts, 1 accepted -> position 0 survives, positions 1,2,3 rejected.
        stats.window(5, 2);
        // Window 3: 2 drafts, 2 accepted -> positions 0,1 survive.
        stats.window(3, 3);

        let rates = stats.position_acceptance_rates();
        assert_eq!(rates.len(), 4);
        assert_eq!(rates[0], (0, 3, 3, 1.0));
        assert_eq!(rates[1], (1, 3, 2, 2.0 / 3.0));
        assert_eq!(rates[2], (2, 2, 1, 0.5));
        assert_eq!(rates[3], (3, 2, 0, 0.0));
        assert_eq!(stats.mean_accepted_drafts(), Some(2.0));
        assert_eq!(
            stats.position_summary(),
            "p0=1.000,p1=0.667,p2=0.500,p3=0.000"
        );
    }
}
