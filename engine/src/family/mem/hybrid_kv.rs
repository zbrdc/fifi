//! Hybrid full-attention + sliding-window KV8 cache and decode-window session sizing over
//! [`FamilySpec`].
//!
//! Some models have a [`FamilySpec`] that mixes full-attention layers with sliding-window layers
//! (and optionally trailing KV-sharing layers). Those models keep linear KV8 planes only on the
//! physical full-attention layers and fixed-size KV8 rings on the physical sliding layers. Every
//! formula here derives directly from the family's [`FamilySpec`] and shared
//! [`kv_ring`](crate::family::kv_ring) arithmetic.

use crate::family::device_budget::KvPlan;
use crate::family::executor::{BatchPolicy, DEFAULT_SESSION_IDLE_TRIM, IDLE_PIECES_PER_TICK};
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::family::seq_plan::SeqCost;
use crate::family::spec::{AttentionKind, FamilySpec};

/// KV8 bytes one context position costs on one layer. This equals one int8 code byte per K and V
/// value plus one fp16 scale per 32-value block of each plane.
pub(crate) fn kv8_layer_bytes(heads: u32, head: u32) -> Option<u64> {
    KvFormat::INT8_G32
        .layer_position_bytes(KvRowShape {
            heads_kv: u64::from(heads),
            head_dim: u64::from(head),
        })
        .ok()
}

fn physical_kinds(spec: &FamilySpec) -> &[AttentionKind] {
    &spec.layers_attention[..spec.first_shared_layer() as usize]
}

fn layer_head(spec: &FamilySpec, kind: AttentionKind) -> u32 {
    match kind {
        AttentionKind::Full => spec.full_head_dim(),
        _ => spec.head_dim,
    }
}

fn layer_kv_heads(spec: &FamilySpec, kind: AttentionKind) -> u32 {
    match kind {
        AttentionKind::Full => spec.full_heads_kv(),
        _ => spec.heads_kv,
    }
}

/// KV8 bytes of one layer of `kind`, for that kind's KV head count and head width.
fn layer_kv8_bytes(spec: &FamilySpec, kind: AttentionKind) -> Option<u64> {
    kv8_layer_bytes(layer_kv_heads(spec, kind), layer_head(spec, kind))
}

/// Linear KV8 cache bytes of one context position across `spec`'s physical full-attention layers.
/// Sliding layers keep fixed-size per-session rings ([`spec_ring_kv8_bytes`]) and trailing shared
/// layers attend into existing physical planes at zero additional cache cost.
pub(crate) fn spec_full_kv8_bytes_per_position(spec: &FamilySpec) -> Option<u64> {
    let mut total = 0u64;
    for &kind in physical_kinds(spec) {
        if kind == AttentionKind::Full {
            total = total.checked_add(layer_kv8_bytes(spec, kind)?)?;
        }
    }
    Some(total)
}

/// Cells of one sliding layer's ring for a step that appends at most `rows` tokens.
pub(crate) fn spec_ring_cells(spec: &FamilySpec, rows: usize) -> Option<usize> {
    crate::family::kv_ring::ring_cells(spec.sliding_window as usize, rows)
}

/// Total KV8 bytes across all physical sliding layers' rings for a step chunk of `rows` tokens.
pub(crate) fn spec_ring_kv8_bytes(spec: &FamilySpec, rows: usize) -> Option<u64> {
    let cells = u64::try_from(spec_ring_cells(spec, rows)?).ok()?;
    let mut total = 0u64;
    for &kind in physical_kinds(spec) {
        if kind != AttentionKind::Full {
            total = total.checked_add(cells.checked_mul(layer_kv8_bytes(spec, kind)?)?)?;
        }
    }
    Some(total)
}

/// Total KV8 bytes of a prefix snapshot of `fed` positions: all `fed` positions on physical
/// full-attention layers plus `min(fed, sliding_window)` positions on physical sliding layers.
pub(crate) fn spec_snapshot_kv8_bytes(spec: &FamilySpec, fed: usize) -> Option<u64> {
    let fed = u64::try_from(fed).ok()?;
    let kept = fed.min(u64::from(spec.sliding_window));
    let mut total = 0u64;
    for &kind in physical_kinds(spec) {
        let positions = if kind == AttentionKind::Full {
            fed
        } else {
            kept
        };
        total = total.checked_add(positions.checked_mul(layer_kv8_bytes(spec, kind)?)?)?;
    }
    Some(total)
}

/// Total KV8 bytes of the sliding layers' kept window (`sliding_window` positions per physical
/// sliding layer) in a prefix snapshot.
pub(crate) fn spec_window_snapshot_kv8_bytes(spec: &FamilySpec) -> Option<u64> {
    let mut total = 0u64;
    for &kind in physical_kinds(spec) {
        if kind != AttentionKind::Full {
            total = total.checked_add(
                u64::from(spec.sliding_window).checked_mul(layer_kv8_bytes(spec, kind)?)?,
            )?;
        }
    }
    Some(total)
}

/// Fixed per-session bytes for a windowed resident executor with raw + capped f32 logits rows of
/// `vocab` entries and two 32-bit position words.
pub(crate) const fn window_seq_fixed_bytes(vocab: u32) -> u64 {
    2 * vocab as u64 * 4 + 8
}

/// Per-session [`SeqCost`] of a hybrid full + sliding KV8 executor at prefill chunk `rows`.
pub(crate) fn spec_hybrid_seq_cost(spec: &FamilySpec, rows: usize) -> Option<SeqCost> {
    Some(SeqCost {
        fixed: window_seq_fixed_bytes(spec.vocab).checked_add(spec_ring_kv8_bytes(spec, rows)?)?,
        per_position: spec_full_kv8_bytes_per_position(spec)?,
    })
}

/// Linear [`KvPlan`] for `positions` context cells of `spec`'s physical full-attention layers.
pub(crate) fn spec_full_kv_plan(spec: &FamilySpec, positions: u64) -> Option<KvPlan> {
    Some(KvPlan {
        positions,
        bytes_per_position: spec_full_kv8_bytes_per_position(spec)?,
    })
}

/// Measured multi-session decode-window batching policy: whole-piece idle prompt work and the
/// default 30-second idle session trim.
pub(crate) fn window_batch_policy() -> BatchPolicy {
    BatchPolicy {
        idle_pieces: IDLE_PIECES_PER_TICK,
        idle_trim: Some(DEFAULT_SESSION_IDLE_TRIM),
    }
}

/// Descending `[64, 32, 16, 8]` prefill chunk ladder. Its bottom rung is the kernel window width.
pub(crate) const WINDOW_PREFILL_LADDER_64_TO_8: &[usize] = &[64, 32, 16, 8];

/// Resolved session count (`None` = auto, `Some(n)` = fixed) and optional startup log note for a
/// single-session decode-graph flag interacting with `max_seqs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GraphSessionChoice {
    pub(crate) explicit_seqs: Option<usize>,
    pub(crate) note: Option<String>,
}

/// Resolves an explicit or automatic session count against a single-session decode-graph opt-in
/// (`graph_flag`, e.g. `"FIFI_BOLT_DECODE_GRAPH=1"`).
pub(crate) fn resolve_decode_graph_sessions(
    graph_flag: &str,
    explicit_seqs: Option<usize>,
    graph_wanted: bool,
) -> GraphSessionChoice {
    match (explicit_seqs, graph_wanted) {
        (None, true) => GraphSessionChoice {
            explicit_seqs: Some(1),
            note: Some(format!(
                "{graph_flag} asks for the decode graph, which serves one session: planning 1 session; set max_seqs to plan more, which turns the graph off"
            )),
        },
        (Some(count), true) if count > 1 => GraphSessionChoice {
            explicit_seqs: Some(count),
            note: Some(format!(
                "max_seqs {count} runs windows, which the decode graph does not capture: {graph_flag} is ignored"
            )),
        },
        _ => GraphSessionChoice {
            explicit_seqs,
            note: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::spec::NEMOTRON_BOLT_E4B;

    #[test]
    fn a_context_position_costs_the_four_full_layers_only() {
        assert_eq!(
            spec_full_kv8_bytes_per_position(&NEMOTRON_BOLT_E4B),
            Some(4 * 2176)
        );
        assert_eq!(
            spec_full_kv8_bytes_per_position(&NEMOTRON_BOLT_E4B),
            Some(8_704)
        );
    }

    #[test]
    fn a_session_holds_the_rings_of_its_sliding_layers_from_its_first_token() {
        assert_eq!(spec_ring_cells(&NEMOTRON_BOLT_E4B, 64), Some(575));
        assert_eq!(
            spec_ring_kv8_bytes(&NEMOTRON_BOLT_E4B, 64),
            Some(20 * 575 * 1088)
        );
        assert_eq!(
            spec_ring_kv8_bytes(&NEMOTRON_BOLT_E4B, 8),
            Some(20 * 519 * 1088)
        );
        assert_eq!(
            spec_window_snapshot_kv8_bytes(&NEMOTRON_BOLT_E4B),
            Some(20 * 512 * 1088)
        );
        let ring = NEMOTRON_BOLT_E4B.kv_ring(AttentionKind::Sliding, 64);
        assert_eq!(ring.cells(usize::MAX), 575);
    }

    #[test]
    fn a_snapshot_costs_every_full_position_and_one_window_of_the_sliding_layers() {
        assert_eq!(
            spec_snapshot_kv8_bytes(&NEMOTRON_BOLT_E4B, 100),
            Some(100 * 30_464)
        );
        assert_eq!(
            spec_snapshot_kv8_bytes(&NEMOTRON_BOLT_E4B, 512),
            Some(512 * 30_464)
        );
        let window = spec_window_snapshot_kv8_bytes(&NEMOTRON_BOLT_E4B).expect("window bytes");
        let per_pos = spec_full_kv8_bytes_per_position(&NEMOTRON_BOLT_E4B).expect("per position");
        for fed in [513usize, 2_000, 32_768] {
            assert_eq!(
                spec_snapshot_kv8_bytes(&NEMOTRON_BOLT_E4B, fed),
                Some(fed as u64 * per_pos + window),
                "fed {fed}"
            );
        }
        assert_eq!(spec_snapshot_kv8_bytes(&NEMOTRON_BOLT_E4B, 0), Some(0));
    }

    #[test]
    fn an_extra_session_costs_its_planes_and_its_window_rows() {
        let cost = spec_hybrid_seq_cost(&NEMOTRON_BOLT_E4B, 64).expect("cost");
        assert_eq!(cost.per_position, 8_704);
        assert_eq!(cost.fixed, 2 * 262_144 * 4 + 8 + 20 * 575 * 1088);
    }

    #[test]
    fn the_ring_cuts_what_a_long_session_costs_by_the_sliding_layers_share() {
        let before = 30_464u64 * 32_768;
        let cost = spec_hybrid_seq_cost(&NEMOTRON_BOLT_E4B, 64).expect("cost");
        let fixed_seq = window_seq_fixed_bytes(NEMOTRON_BOLT_E4B.vocab);
        let after = cost.per_position * 32_768 + (cost.fixed - fixed_seq);
        assert!(after * 3 < before, "{after} against {before}");
    }

    #[test]
    fn an_explicit_decode_graph_with_an_automatic_count_plans_one_session() {
        let flag = "FIFI_BOLT_DECODE_GRAPH=1";
        let ask = resolve_decode_graph_sessions(flag, None, true);
        assert_eq!(ask.explicit_seqs, Some(1));
        assert!(ask.note.expect("a reason").contains(flag));
        let ask = resolve_decode_graph_sessions(flag, Some(4), true);
        assert_eq!(ask.explicit_seqs, Some(4));
        assert!(ask.note.expect("a reason").contains("is ignored"));
        assert_eq!(
            resolve_decode_graph_sessions(flag, Some(1), true).note,
            None
        );
        let ask = resolve_decode_graph_sessions(flag, None, false);
        assert_eq!((ask.explicit_seqs, ask.note), (None, None));
    }

    #[test]
    fn the_default_plans_what_the_card_funds_without_a_session_cap() {
        use crate::family::seq_plan::{SeqInputs, plan_seqs};
        let mib = |value: f64| (value * f64::from(1u32 << 20)) as u64;
        let cost = spec_hybrid_seq_cost(&NEMOTRON_BOLT_E4B, 8).expect("cost");
        let fixed_seq = window_seq_fixed_bytes(NEMOTRON_BOLT_E4B.vocab);
        let first_session = cost.per_position * 32_768 + (cost.fixed - fixed_seq);
        let plan = |card_mib: f64| {
            let free = mib(card_mib - 300.0 - 4_033.5 - 9.0) - first_session;
            let ceiling = 64;
            plan_seqs(
                SeqInputs {
                    free,
                    headroom: crate::family::mem::DEVICE.bolt_headroom,
                    cost,
                    context: 32_768,
                    row_cap: ceiling,
                    ceiling,
                },
                None,
            )
            .expect("plan")
        };
        assert_eq!(plan(6_144.0).seqs, 4);
        assert_eq!(plan(8_192.0).seqs, 11);
    }

    #[test]
    fn window_policy_opts_into_whole_piece_budget_and_thirty_second_trim() {
        let policy = window_batch_policy();
        assert_eq!(policy.idle_pieces, 8);
        assert_eq!(policy.idle_trim, Some(std::time::Duration::from_secs(30)));
        assert_ne!(policy, BatchPolicy::default());
    }

    #[test]
    fn the_headroom_keeps_half_a_gib_free() {
        assert_eq!(crate::family::mem::DEVICE.bolt_headroom, 512 << 20);
    }

    #[test]
    fn one_layer_costs_codes_plus_scales() {
        assert_eq!(kv8_layer_bytes(2, 256), Some(1088));
        assert_eq!(kv8_layer_bytes(2, 512), Some(2176));
        assert_eq!(kv8_layer_bytes(8, 256), Some(4352));
        assert_eq!(kv8_layer_bytes(1, 512), Some(1088));
        // Neither truncate a partial scale group nor wrap the two-plane charge.
        assert_eq!(kv8_layer_bytes(1, 33), None);
        assert_eq!(kv8_layer_bytes(u32::MAX, u32::MAX - 31), None);
    }

    #[test]
    fn the_full_layers_charge_their_own_kv_heads() {
        // Ten full layers of four heads at 512; the fifty sliding layers keep sixteen at 256.
        let spec = crate::family::spec::GEMMA4_31B_IT;
        assert_eq!(spec_full_kv8_bytes_per_position(&spec), Some(10 * 4_352));
        assert_eq!(
            spec_full_kv8_bytes_per_position(&NEMOTRON_BOLT_E4B),
            Some(8_704)
        );
        let cells = u64::try_from(spec_ring_cells(&spec, 1).unwrap()).unwrap();
        assert_eq!(spec_ring_kv8_bytes(&spec, 1), Some(cells * 50 * 8_704));
    }

    #[test]
    fn the_shared_layers_cost_nothing() {
        let spec = NEMOTRON_BOLT_E4B;
        assert_eq!(spec.first_shared_layer(), 24);
        assert_eq!(spec.layers, 42);
    }

    #[test]
    fn the_plan_reports_the_cell_count_charge() {
        let plan = spec_full_kv_plan(&NEMOTRON_BOLT_E4B, 32_768).expect("bounded plan");
        assert_eq!(plan.positions, 32_768);
        assert_eq!(plan.bytes_per_position, 8_704);
        assert_eq!(plan.positions * plan.bytes_per_position, 285_212_672);
    }
}
