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
    /// `NemotronStack::step_parts_deferred`.
    Nemotron35ExactBatch,
    /// `BoltServe` -> `step_rows_drawn` -> `decode_rows_draw` -> `step_window` (Gemma4 CUDA).
    Gemma4BoltWindow,
    /// `Q36Executor` -> `step_rows` -> `decode_rows` -> `run_rows` (Qwen3.6 MLX resident).
    Q36MlxWindow,
    /// `FlintExecutor` -> `step_rows` -> `decode_rows` (Flint MLX resident).
    FlintMlxWindow,
    /// `MetalPartHost` -> `MetalStepRunner::step_window_logits` (shared Metal pooled).
    MetalStepWindow,
    /// `SerialPartHost` -> `decode_metal_parts_resident` (Inkling-2 Mini Metal).
    InklingMetalWindow,
}

impl WindowPath {
    pub(crate) const ALL: [WindowPath; 9] = [
        WindowPath::LoopStepCard,
        WindowPath::Q36ResidentWindow,
        WindowPath::FlashNextPooled,
        WindowPath::Nemotron35ExactBatch,
        WindowPath::Gemma4BoltWindow,
        WindowPath::Q36MlxWindow,
        WindowPath::FlintMlxWindow,
        WindowPath::MetalStepWindow,
        WindowPath::InklingMetalWindow,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            WindowPath::LoopStepCard => "loop_step_card",
            WindowPath::Q36ResidentWindow => "q36_resident_window",
            WindowPath::FlashNextPooled => "flash_next_pooled",
            WindowPath::Nemotron35ExactBatch => "nemotron35_exact_batch",
            WindowPath::Gemma4BoltWindow => "gemma4_bolt_window",
            WindowPath::Q36MlxWindow => "q36_mlx_window",
            WindowPath::FlintMlxWindow => "flint_mlx_window",
            WindowPath::MetalStepWindow => "metal_step_window",
            WindowPath::InklingMetalWindow => "inkling_metal_window",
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
/// Width 1 is the one-row decode, the parity reference every probe compares against, hence `Exact`
/// on all nine paths. Widths 2..=8 are `Unverified` everywhere. The landed pooled measurement used
/// the routed Qwen3.6-35B-A3B-Q4_K_M checkpoint on RTX 3090 (2026-12-17). That receipt sits in
/// `doc/reference/window-parity-sweep.md` (pooled section) and the `EXACT_BATCH_ROWS` doc in
/// `step/mod.rs`. The measurement found 5 to 8 of 8 rows differing per session, max absolute logit
/// difference 0.164 to 1.025, and 4 of 160 greedy flips. Meanwhile, the dense synthetic
/// per-operation proof stays exact for 1..=8. Muse Glimmer CUDA also runs on `LoopStep`
/// (`family/step/loop_step/serve.rs`). F16 split-KV `min_keys` (`multi_row_attend_min_keys`)
/// and final RMSNorm dispatch (`launch_rmsnorm_q8`) were fixed first. The 2026-12-27 four-session
/// Muse Glimmer 1.5 RTX 3090 measurement (`doc/reference/window-parity-sweep.md`, `#172`) then
/// matched single-row decode bit-exact (`greedy_flips=0`, `max_abs_diff=0.000000`). It replaced the
/// 2026-12-20 2-of-4 greedy mismatch. `LoopStepCard` remains `Unverified` above width 1 because
/// routed Qwen3.6 still lacks a qualified bound under the weakest-class rule. The resident
/// `run_window_body`, Flash-Next, Nemotron35, and Gemma4 Bolt routes have no landed receipt. Live
/// Apple silicon Mac receipts exist for `Q36MlxWindow` (short prompt), `FlintMlxWindow` (`M=4`),
/// and `MetalStepWindow` (`4`-peer `F16`/`Q8`). `InklingMetalWindow` has synthetic parity only.
/// All nine paths stay `Unverified` above width 1 pending qualified bounds.
const TABLE: [(WindowPath, [WindowConformance; EXACT_BATCH_ROWS]); 9] = [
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
    (
        WindowPath::Gemma4BoltWindow,
        unverified_above_one_row("no pooled receipt for the Gemma4 Bolt window"),
    ),
    (
        WindowPath::Q36MlxWindow,
        unverified_above_one_row(
            "live short-prompt receipt only; no qualified tolerance bound across depths",
        ),
    ),
    (
        WindowPath::FlintMlxWindow,
        unverified_above_one_row(
            "opt-in; live M=4 parity receipt only; no qualified tolerance bound",
        ),
    ),
    (
        WindowPath::MetalStepWindow,
        unverified_above_one_row(
            "opt-in; live 4-peer F16/Q8 receipts only; no qualified tolerance bound",
        ),
    ),
    (
        WindowPath::InklingMetalWindow,
        unverified_above_one_row("opt-in; synthetic parity only; no live pooled receipt"),
    ),
];

/// Width 1 is the one-row reference (`Exact`). Every wider row carries the path's note.
const fn unverified_above_one_row(note: &'static str) -> [WindowConformance; EXACT_BATCH_ROWS] {
    let mut row = [WindowConformance::Unverified { note }; EXACT_BATCH_ROWS];
    row[0] = WindowConformance::Exact;
    row
}

/// The recorded class of `path` at `width`. Widths outside the exact batch window are
/// `Unsupported`. The record never widens a device launch.
pub(crate) fn window_conformance(path: WindowPath, width: usize) -> WindowConformance {
    if width == 0 || width > EXACT_BATCH_ROWS {
        return WindowConformance::Unsupported {
            reason: "outside the exact batch window (1..=8)",
        };
    }
    TABLE[path as usize].1[width - 1]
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
        // (start, end, class word, Unverified note) per run of equal class and note.
        let mut runs: Vec<(usize, usize, &'static str, Option<&'static str>)> = Vec::new();
        for width in 1..=EXACT_BATCH_ROWS {
            let conformance = window_conformance(path, width);
            let word = class_word(conformance);
            let note = match conformance {
                WindowConformance::Unverified { note } => Some(note),
                _ => None,
            };
            match runs.last_mut() {
                Some((_, end, run_word, run_note)) if *run_word == word && *run_note == note => {
                    *end = width
                }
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
    fn widths_outside_the_contract_fail_closed() {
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
        for (index, path) in WindowPath::ALL.into_iter().enumerate() {
            assert_eq!(path as usize, index);
        }
        for (index, (path, row)) in TABLE.iter().enumerate() {
            assert_eq!(*path, WindowPath::ALL[index]);
            assert_eq!(row.len(), EXACT_BATCH_ROWS);
        }
    }

    #[test]
    fn the_summary_names_every_path_and_pins_the_record() {
        let summary = window_conformance_summary();
        let mut seen = std::collections::HashSet::new();
        for path in WindowPath::ALL {
            assert!(!path.name().is_empty());
            assert!(seen.insert(path.name()), "duplicate name {}", path.name());
            assert!(summary.contains(path.name()), "{summary}");
        }
        assert_eq!(
            summary,
            "loop_step_card: w1 exact; w2..=8 unverified (pooled measured non-exact on routed Qwen3.6; no qualified bound)\n\
             q36_resident_window: w1 exact; w2..=8 unverified (no landed receipt for run_window_body)\n\
             flash_next_pooled: w1 exact; w2..=8 unverified (no pooled receipt)\n\
             nemotron35_exact_batch: w1 exact; w2..=8 unverified (no pooled receipt)\n\
             gemma4_bolt_window: w1 exact; w2..=8 unverified (no pooled receipt for the Gemma4 Bolt window)\n\
             q36_mlx_window: w1 exact; w2..=8 unverified (live short-prompt receipt only; no qualified tolerance bound across depths)\n\
             flint_mlx_window: w1 exact; w2..=8 unverified (opt-in; live M=4 parity receipt only; no qualified tolerance bound)\n\
             metal_step_window: w1 exact; w2..=8 unverified (opt-in; live 4-peer F16/Q8 receipts only; no qualified tolerance bound)\n\
             inkling_metal_window: w1 exact; w2..=8 unverified (opt-in; synthetic parity only; no live pooled receipt)"
        );
    }
}
