//! Window-level decode conformance record per executor path: a static record of
//! what main proves, not a measurement. Evidence comes from the `window_parity.rs` probes
//! (test + CUDA only) and `doc/reference/window-parity-sweep.md`.

use super::EXACT_BATCH_ROWS;

/// The width-keyed decode-window entry points a served batched decode can take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowPath {
    /// `CardDevice::step_parts_drawn` -> `LoopStep::step_parts_drawn` (shared route).
    LoopStepCard,
    /// `QwenResidentStep` -> `step_parts_drawn_impl` -> `run_window_body` (specialist route).
    Q36ResidentWindow,
    /// `FlashDeviceStep::step_parts_drawn`.
    FlashNextPooled,
    /// `NemotronStack::step_parts`.
    Nemotron35ExactBatch,
}

impl WindowPath {
    pub(crate) const ALL: [WindowPath; 4] = [
        WindowPath::LoopStepCard,
        WindowPath::Q36ResidentWindow,
        WindowPath::FlashNextPooled,
        WindowPath::Nemotron35ExactBatch,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            WindowPath::LoopStepCard => "loop_step_card",
            WindowPath::Q36ResidentWindow => "q36_resident_window",
            WindowPath::FlashNextPooled => "flash_next_pooled",
            WindowPath::Nemotron35ExactBatch => "nemotron35_exact_batch",
        }
    }
}

/// The conformance class of one executor path at one window width. `Unverified` mirrors
/// `PlanNumerics::Unclassified`: measured non-exact or unmeasured, with no qualified bound.
/// `Tolerance` is reserved for a qualified bound, which does not exist today.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum WindowConformance {
    Exact,
    #[allow(
        dead_code,
        reason = "reserved for a qualified tolerance bound; no served pooled window has one today"
    )]
    Tolerance {
        max_abs_diff: f32,
        greedy_flips: u32,
        evidence: &'static str,
    },
    Unsupported {
        reason: &'static str,
    },
    Unverified {
        note: &'static str,
    },
}

/// What main proves per path and width (width `w` -> index `w - 1`). Weakest-class rule: a
/// path's class is the weakest class proven across its known geometries and checkpoints, so a
/// dense-fixture `Exact` never upgrades the served pooled window.
///
/// Width 1 is the one-row decode every parity probe compares against, hence `Exact` on all
/// four paths. Widths 2..=8 are `Unverified` everywhere: the landed pooled measurement on the
/// routed Qwen3.6-35B-A3B-Q4_K_M checkpoint (RTX 3090, 2026-12-17;
/// `doc/reference/window-parity-sweep.md` pooled section and the `EXACT_BATCH_ROWS` doc in
/// `step/mod.rs`) found 5 to 8 of 8 rows differing per session, max absolute logit difference
/// 0.164 to 1.025, and 4 of 160 greedy flips, while the dense synthetic per-operation proof
/// stays exact for 1..=8. The resident `run_window_body`, Flash-Next and Nemotron35 pooled
/// routes have no landed receipt at all.
const TABLE: [(WindowPath, [WindowConformance; EXACT_BATCH_ROWS]); 4] = [
    (
        WindowPath::LoopStepCard,
        unverified_above_one_row("pooled measured non-exact on routed Qwen3.6; no qualified bound"),
    ),
    (
        WindowPath::Q36ResidentWindow,
        unverified_above_one_row("no landed receipt for run_window_body"),
    ),
    (
        WindowPath::FlashNextPooled,
        unverified_above_one_row("no pooled receipt"),
    ),
    (
        WindowPath::Nemotron35ExactBatch,
        unverified_above_one_row("no pooled receipt"),
    ),
];

/// Width 1 is the one-row reference (`Exact`); every wider row carries the path's note.
const fn unverified_above_one_row(note: &'static str) -> [WindowConformance; EXACT_BATCH_ROWS] {
    let mut row = [WindowConformance::Unverified { note }; EXACT_BATCH_ROWS];
    row[0] = WindowConformance::Exact;
    row
}

/// The recorded class of `path` at `width`. Widths outside the exact batch window are
/// `Unsupported`; the record never widens a device launch.
pub(crate) fn window_conformance(path: WindowPath, width: usize) -> WindowConformance {
    if width == 0 || width > EXACT_BATCH_ROWS {
        return WindowConformance::Unsupported {
            reason: "outside the exact batch window (1..=8)",
        };
    }
    TABLE[path as usize].1[width - 1]
}

/// Closed string lookup; an unknown name fails closed to `None`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the string form of the closed path set for report consumers; host tests exercise it until a report parser lands"
    )
)]
pub(crate) fn window_path_by_name(name: &str) -> Option<WindowPath> {
    WindowPath::ALL.into_iter().find(|path| path.name() == name)
}

fn class_word(conformance: WindowConformance) -> &'static str {
    match conformance {
        WindowConformance::Exact => "exact",
        WindowConformance::Tolerance { .. } => "tolerance",
        WindowConformance::Unsupported { .. } => "unsupported",
        WindowConformance::Unverified { .. } => "unverified",
    }
}

/// One compact line per path over widths 1..=EXACT_BATCH_ROWS, rendered from the table so the
/// surfaced record cannot drift from it. Pinned by a host test.
pub(crate) fn window_conformance_summary() -> String {
    let mut lines = Vec::new();
    for path in WindowPath::ALL {
        // (start, end, class word, first Unverified note) per run of equal classes.
        let mut runs: Vec<(usize, usize, &'static str, Option<&'static str>)> = Vec::new();
        for width in 1..=EXACT_BATCH_ROWS {
            let conformance = window_conformance(path, width);
            let word = class_word(conformance);
            let note = match conformance {
                WindowConformance::Unverified { note } => Some(note),
                _ => None,
            };
            match runs.last_mut() {
                Some((_, end, run_word, _)) if *run_word == word => *end = width,
                _ => runs.push((width, width, word, note)),
            }
        }
        let rendered: Vec<String> = runs
            .iter()
            .map(|&(start, end, word, note)| {
                let range = if start == end {
                    format!("w{start}")
                } else {
                    format!("w{start}..={end}")
                };
                match note {
                    Some(note) => format!("{range} {word} ({note})"),
                    None => format!("{range} {word}"),
                }
            })
            .collect();
        lines.push(format!("{}: {}", path.name(), rendered.join("; ")));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_path_classifies_every_qualified_width() {
        for path in WindowPath::ALL {
            assert_eq!(window_conformance(path, 1), WindowConformance::Exact);
            for width in 1..=EXACT_BATCH_ROWS {
                assert!(
                    !matches!(
                        window_conformance(path, width),
                        WindowConformance::Unsupported { .. }
                    ),
                    "{} at width {width} must be classified",
                    path.name()
                );
            }
        }
    }

    #[test]
    fn widths_outside_the_contract_and_unknown_names_fail_closed() {
        for path in WindowPath::ALL {
            for width in [0, EXACT_BATCH_ROWS + 1, usize::MAX] {
                assert_eq!(
                    window_conformance(path, width),
                    WindowConformance::Unsupported {
                        reason: "outside the exact batch window (1..=8)"
                    }
                );
            }
        }
        assert_eq!(window_path_by_name("not-a-path"), None);
        assert_eq!(window_path_by_name(""), None);
        for path in WindowPath::ALL {
            assert_eq!(window_path_by_name(path.name()), Some(path));
        }
    }

    /// Honesty ratchet: no served pooled window may claim `Exact` above one row, and
    /// none may claim `Tolerance` while no qualified bound exists. Upgrading any entry requires
    /// a fresh admitted device receipt on the exact path, geometry and checkpoint, edited into
    /// the table in the same commit as this pin.
    #[test]
    fn no_pooled_path_claims_exact_above_one_row() {
        for path in WindowPath::ALL {
            for width in 2..=EXACT_BATCH_ROWS {
                let conformance = window_conformance(path, width);
                assert!(
                    !matches!(
                        conformance,
                        WindowConformance::Exact | WindowConformance::Tolerance { .. }
                    ),
                    "{} at width {width} claims a conformance main does not prove: {conformance:?}",
                    path.name()
                );
            }
        }
    }

    #[test]
    fn the_table_matches_exact_batch_rows() {
        assert_eq!(EXACT_BATCH_ROWS, 8);
        assert_eq!(TABLE.len(), WindowPath::ALL.len());
        for (index, (path, row)) in TABLE.iter().enumerate() {
            assert_eq!(*path, WindowPath::ALL[index]);
            assert_eq!(row.len(), EXACT_BATCH_ROWS);
        }
    }

    #[test]
    fn the_summary_names_every_path_and_pins_the_record() {
        let summary = window_conformance_summary();
        for path in WindowPath::ALL {
            assert!(summary.contains(path.name()), "{summary}");
        }
        assert_eq!(
            summary,
            "loop_step_card: w1 exact; w2..=8 unverified (pooled measured non-exact on routed Qwen3.6; no qualified bound)\n\
             q36_resident_window: w1 exact; w2..=8 unverified (no landed receipt for run_window_body)\n\
             flash_next_pooled: w1 exact; w2..=8 unverified (no pooled receipt)\n\
             nemotron35_exact_batch: w1 exact; w2..=8 unverified (no pooled receipt)"
        );
    }
}
