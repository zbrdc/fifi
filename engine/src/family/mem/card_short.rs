//! Shared card-short lower-rung planner for routed-expert CUDA starts.
//!
//! For a card that cannot carry the full resident checkpoint, [`decide_for`] puts one question to
//! the shared expert bank ladder ([`choose_tier`]). The question is whether card + host (or card +
//! disk page-cache streaming) can serve the tiered path. The planner funds up to the target session
//! count beside the banks without giving up more
//! than [`crate::family::card_fit::SESSION_SLOT_GIVE_UP_PERCENT`]% of the single-session slots.

use crate::family::expert_bank::bank_tier::{CardBudget, TierBudget, TierChoice, choose_tier};

/// Host bytes the tiered path keeps beside the mapped experts: the CPU pool's scratch and the
/// process heap.
const HOST_OVERHEAD_BYTES: u64 = crate::family::mem::HOST_HEADROOM_BYTES;

/// The idle parts the sessions executor builds beside its sessions' own: the part the step runs
/// while no session does.
const TIERED_IDLE_PARTS: usize = 1;

/// The return value is the device bytes a tiered start keeps beside its banks for `sessions`
/// sessions. The planner sizes the slots against this figure. The bank attach leaves the exact
/// same figure.
pub(crate) fn tiered_session_reserve(part_bytes: u64, sessions: usize) -> Option<u64> {
    crate::family::card_fit::session_reserve_bytes(part_bytes, sessions, TIERED_IDLE_PARTS)
}

/// The figures of one start's card admission, before any weight is uploaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CardFigures {
    pub(crate) free: u64,
    pub(crate) tensors: u64,
    pub(crate) expert_bytes: u64,
    pub(crate) kv_cache: u64,
    pub(crate) work: u64,
    pub(crate) headroom: u64,
    pub(crate) tiered_headroom: u64,
    pub(crate) slot_bytes: u64,
    pub(crate) after_load_floor: u64,
    pub(crate) kv_credit: u64,
    pub(crate) session_part_bytes: u64,
    pub(crate) sessions: usize,
    pub(crate) sessions_named: bool,
    pub(crate) layers: usize,
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
}

impl CardFigures {
    /// Bytes the device admission compares to free VRAM.
    pub(crate) fn needed(&self) -> Option<u64> {
        self.needed_with_credit(0)
    }

    fn needed_with_credit(&self, credit: u64) -> Option<u64> {
        let planned = [
            self.kv_cache.saturating_sub(credit),
            self.work,
            self.headroom,
        ]
        .into_iter()
        .try_fold(self.tensors, u64::checked_add)?;
        let after_load = self.tensors.checked_add(self.after_load_floor)?;
        Some(planned.max(after_load))
    }
}

/// What a card-short start serves: the shortfall and the ladder's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CardShort {
    pub(crate) label: &'static str,
    pub(crate) short_by: u64,
    pub(crate) needed: u64,
    pub(crate) free: u64,
    pub(crate) host_bytes: u64,
    pub(crate) from_disk: bool,
    pub(crate) sessions: usize,
    pub(crate) slots_one: usize,
    pub(crate) slots: usize,
}

impl CardShort {
    fn sessions_note(&self, admitted_slots: usize) -> String {
        if self.sessions <= 1 {
            return String::new();
        }
        format!(
            ", {} sessions funded beside the banks ({} slots/layer given up for them)",
            self.sessions,
            self.slots_one.saturating_sub(admitted_slots)
        )
    }

    /// Startup announcement line after the banks exist.
    pub(crate) fn line(&self, slots: usize, context: usize) -> String {
        let experts = if self.from_disk {
            format!(
                "experts streamed from disk through the page cache (the host cannot hold their \
                 {} bytes)",
                self.host_bytes
            )
        } else {
            format!("experts on host ({} bytes)", self.host_bytes)
        };
        format!(
            "{}: card short by {} bytes (needs {} tensors+KV+headroom, has {} free): \
             serving tiered, {slots} slots/layer on card, {experts}, context {context}{}",
            self.label,
            self.short_by,
            self.needed,
            self.free,
            self.sessions_note(slots)
        )
    }
}

/// The ladder's verdict on one start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CardVerdict {
    Fits,
    Short(CardShort),
    Refused { line: String },
}

/// Evaluates the card-short ladder for `label` (e.g. `"q36 cuda"`).
pub(crate) fn decide_for(
    label: &'static str,
    figures: &CardFigures,
    host_available: u64,
) -> CardVerdict {
    let Some(needed) = figures.needed() else {
        return CardVerdict::Fits;
    };
    let ladder = |sessions: usize| {
        let reserve =
            tiered_session_reserve(figures.session_part_bytes, sessions).unwrap_or(u64::MAX);
        choose_tier(&TierBudget {
            record_bytes: 0,
            layers: figures.layers,
            experts: figures.experts,
            slots: 0,
            max_spare_places: 0,
            min_spare_places: 0,
            overhead_bytes: HOST_OVERHEAD_BYTES,
            cache_floor: 0,
            ring_bytes: 0,
            available: host_available,
            card: Some(CardBudget {
                free: figures.free,
                demand: needed,
                expert_bytes: figures.expert_bytes,
                slot_bytes: figures.slot_bytes,
                min_slots: figures.top_k,
                carry_reserve: figures
                    .tiered_headroom
                    .saturating_sub(figures.headroom)
                    .saturating_add(reserve),
                kv_credit: needed.saturating_sub(
                    figures
                        .needed_with_credit(figures.kv_credit)
                        .unwrap_or(needed),
                ),
            }),
        })
    };
    let carried = |choice: &Result<TierChoice, crate::EngError>| match choice {
        Ok(TierChoice::CardTiered { slots, .. } | TierChoice::CardDisk { slots }) => Some(*slots),
        _ => None,
    };
    let one = ladder(1);
    let slots_one = carried(&one).unwrap_or(0);
    let slots_at = |sessions: usize| carried(&ladder(sessions));
    let funded = crate::family::card_fit::funded_sessions(
        figures.sessions.max(1),
        figures.sessions_named,
        &slots_at,
    );
    if figures.sessions_named && figures.sessions > 1 && funded.is_none() && slots_one > 0 {
        return CardVerdict::Refused {
            line: format!(
                "{label}: card short by {} bytes (needs {needed} tensors+KV+headroom, has {} \
                 free): the card funds one session beside the minimum banks, not the {} that \
                 max_seqs names",
                needed.saturating_sub(figures.free),
                figures.free,
                figures.sessions
            ),
        };
    }
    let sessions = funded.unwrap_or(1);
    let chosen = if sessions > 1 { ladder(sessions) } else { one };
    let short = |host_bytes: u64, from_disk: bool, slots: usize| {
        CardVerdict::Short(CardShort {
            label,
            short_by: needed.saturating_sub(figures.free),
            needed,
            free: figures.free,
            host_bytes,
            from_disk,
            sessions,
            slots_one,
            slots,
        })
    };
    match chosen {
        Ok(TierChoice::CardTiered { host_bytes, slots }) => short(host_bytes, false, slots),
        Ok(TierChoice::CardDisk { slots }) => short(figures.expert_bytes, true, slots),
        Ok(_) => CardVerdict::Fits,
        Err(refusal) => CardVerdict::Refused {
            line: format!(
                "{label}: card short by {} bytes (needs {needed} tensors+KV+headroom, has {} \
                 free): the tiered path is not available: {}",
                needed.saturating_sub(figures.free),
                figures.free,
                refusal.describe()
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const LABEL: &str = "q36 cuda";

    fn decide(figures: &CardFigures, host_available: u64) -> CardVerdict {
        decide_for(LABEL, figures, host_available)
    }

    fn figures(free: u64) -> CardFigures {
        CardFigures {
            free,
            tensors: 20_408_576_512,
            expert_bytes: 18_900_000_000,
            kv_cache: 671_088_640,
            work: 0,
            headroom: GIB,
            tiered_headroom: GIB,
            slot_bytes: 1_769_472,
            after_load_floor: 0,
            kv_credit: 0,
            session_part_bytes: 0,
            sessions: 1,
            sessions_named: false,
            layers: 40,
            experts: 256,
            top_k: 8,
        }
    }

    #[test]
    fn the_needed_bytes_are_the_device_admissions_sum() {
        assert_eq!(figures(0).needed(), Some(22_153_406_976));
    }

    #[test]
    fn a_card_that_carries_the_load_changes_nothing() {
        for free in [22_153_406_976, 22_153_406_977, 24 * GIB] {
            assert_eq!(
                decide(&figures(free), 64 * GIB),
                CardVerdict::Fits,
                "{free}"
            );
        }
    }

    #[test]
    fn a_short_card_with_room_on_the_host_serves_tiered() {
        let free = 5_805_441_024;
        match decide(&figures(free), 64 * GIB) {
            CardVerdict::Short(short) => {
                assert_eq!(short.needed, 22_153_406_976);
                assert_eq!(short.free, free);
                assert_eq!(short.short_by, 22_153_406_976 - free);
                assert_eq!(short.host_bytes, 18_900_000_000);
                let line = short.line(40, 32_768);
                assert!(
                    line.starts_with(
                        "q36 cuda: card short by 16347965952 bytes (needs 22153406976 \
                         tensors+KV+headroom, has 5805441024 free): serving tiered, 40 \
                         slots/layer on card, experts on host"
                    ),
                    "{line}"
                );
                assert!(line.ends_with("context 32768"), "{line}");
            }
            other => panic!("expected the lower rung, got {other:?}"),
        }
    }

    #[test]
    fn a_card_too_small_for_even_the_minimum_banks_keeps_its_refusal() {
        let enough = 3_253_406_976 + 566_231_040;
        assert!(matches!(
            decide(&figures(enough), 64 * GIB),
            CardVerdict::Short(_)
        ));
        match decide(&figures(enough - 1), 64 * GIB) {
            CardVerdict::Refused { line } => {
                assert!(line.contains("the tiered path is not available"), "{line}");
                assert!(line.contains("needs 22153406976"), "{line}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_host_without_room_for_the_experts_streams_them_from_disk() {
        match decide(&figures(5_805_441_024), 10 * GIB) {
            CardVerdict::Short(short) => {
                assert!(short.from_disk);
                assert_eq!(short.host_bytes, 18_900_000_000);
                let line = short.line(40, 32_768);
                assert!(line.contains("streamed from disk"), "{line}");
                assert!(line.contains("18900000000 bytes"), "{line}");
            }
            other => panic!("expected the disk rung, got {other:?}"),
        }
    }

    #[test]
    fn a_host_without_room_for_its_own_overhead_names_both_figures() {
        match decide(&figures(5_805_441_024), HOST_OVERHEAD_BYTES - 1) {
            CardVerdict::Refused { line } => {
                assert!(line.contains("card short by 16347965952 bytes"), "{line}");
                assert!(line.contains("1073741823"), "{line}");
                assert!(line.contains("18900000000 expert bytes"), "{line}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
        assert!(matches!(
            decide(&figures(5_805_441_024), HOST_OVERHEAD_BYTES),
            CardVerdict::Short(_)
        ));
    }

    #[test]
    fn a_card_that_leaves_the_weights_below_the_floor_is_short_at_any_context() {
        let floor = crate::family::mem::DEVICE.load_unplanned + GIB;
        let at = |free: u64| CardFigures {
            after_load_floor: floor,
            kv_cache: 9_216 * 24_576,
            headroom: 256 << 20,
            ..figures(free)
        };
        let weights = 20_408_576_512u64;
        assert_eq!(at(0).needed(), Some(weights + floor));
        assert_eq!(decide(&at(weights + floor), 64 * GIB), CardVerdict::Fits);
        for free in [21_600_468_992, 21_300_000_000] {
            match decide(&at(free), 64 * GIB) {
                CardVerdict::Short(short) => {
                    assert_eq!(short.needed, weights + floor, "{free}");
                    assert_eq!(short.short_by, weights + floor - free, "{free}");
                    assert!(!short.from_disk, "{free}");
                }
                other => panic!("{free}: expected the lower rung, got {other:?}"),
            }
        }
        assert_eq!(
            decide(
                &CardFigures {
                    after_load_floor: 0,
                    ..at(21_600_468_992)
                },
                64 * GIB
            ),
            CardVerdict::Fits
        );
    }

    #[test]
    fn the_sessions_are_funded_from_the_slots_up_to_a_quarter_of_them() {
        let part = 95u64 << 20;
        let at = |sessions: usize| CardFigures {
            session_part_bytes: part,
            sessions,
            ..figures(21_300_000_000)
        };
        let mut seen = Vec::new();
        for target in 1..=8 {
            match decide(&at(target), 64 * GIB) {
                CardVerdict::Short(short) => {
                    seen.push((target, short.sessions, short.slots, short.slots_one));
                }
                other => panic!("target {target}: {other:?}"),
            }
        }
        let one = seen[0].2;
        for &(target, sessions, slots, slots_one) in &seen {
            assert!((1..=target).contains(&sessions), "{seen:?}");
            assert_eq!(slots_one, one, "{seen:?}");
            assert!(slots * 4 >= one * 3, "{seen:?}");
        }
        assert!(
            seen.windows(2).all(|pair| pair[1].2 <= pair[0].2),
            "{seen:?}"
        );
        assert_eq!(seen[3].1, 4, "{seen:?}");
        let line = match decide(&at(4), 64 * GIB) {
            CardVerdict::Short(short) => short.line(short.slots - 1, 32_768),
            other => panic!("{other:?}"),
        };
        let given_up = one - (seen[3].2 - 1);
        assert!(
            line.contains(&format!(
                "4 sessions funded beside the banks ({given_up} slots/layer given up for them)"
            )),
            "{line}"
        );
    }

    #[test]
    fn the_planner_reserve_is_the_attach_reserve() {
        let part = 95u64 << 20;
        for sessions in 1..=8 {
            let reserve = tiered_session_reserve(part, sessions).expect("fits u64");
            let parts = sessions as u64;
            let slack = if sessions > 1 {
                crate::family::card_fit::SESSION_PLAN_SLACK_BYTES
            } else {
                0
            };
            assert_eq!(reserve, part * parts + slack, "{sessions} sessions");
        }
        let at = |sessions: usize| CardFigures {
            session_part_bytes: part,
            sessions,
            sessions_named: true,
            ..figures(21_300_000_000)
        };
        let slots_of = |sessions: usize| match decide(&at(sessions), 64 * GIB) {
            CardVerdict::Short(short) => short.slots,
            other => panic!("{other:?}"),
        };
        let per_slot = 1_769_472u64 * 40;
        let extra =
            tiered_session_reserve(part, 4).unwrap() - tiered_session_reserve(part, 1).unwrap();
        let lost = slots_of(1) - slots_of(4);
        assert!(
            (lost as u64) * per_slot <= extra + per_slot && (lost as u64 + 1) * per_slot > extra,
            "{lost} slots lost for {extra} bytes"
        );
    }

    #[test]
    fn a_card_with_room_for_the_minimum_banks_funds_one_session() {
        let enough = 3_253_406_976 + 566_231_040 + (95 << 20);
        let tight = CardFigures {
            session_part_bytes: 95 << 20,
            sessions: 4,
            ..figures(enough)
        };
        match decide(&tight, 64 * GIB) {
            CardVerdict::Short(short) => {
                assert_eq!(short.sessions, 1);
                assert_eq!(short.slots, short.slots_one);
                assert!(!short.line(8, 32_768).contains("sessions funded"));
            }
            other => panic!("expected the lower rung, got {other:?}"),
        }
    }

    #[test]
    fn a_named_session_count_the_card_cannot_fund_is_refused_by_name() {
        let enough = 3_253_406_976 + 566_231_040 + (95 << 20);
        let named = CardFigures {
            session_part_bytes: 95 << 20,
            sessions: 3,
            sessions_named: true,
            ..figures(enough)
        };
        match decide(&named, 64 * GIB) {
            CardVerdict::Refused { line } => {
                assert!(line.contains("funds one session"), "{line}");
                assert!(line.contains("max_seqs names"), "{line}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
        let roomy = CardFigures {
            free: 21_300_000_000,
            ..named
        };
        match decide(&roomy, 64 * GIB) {
            CardVerdict::Short(short) => assert_eq!(short.sessions, 3),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_cache_the_executor_gives_back_is_taken_by_the_banks() {
        let credit = 584_000_000u64;
        let without = |free: u64| match decide(&figures(free), 64 * GIB) {
            CardVerdict::Short(short) => short.slots,
            other => panic!("{other:?}"),
        };
        let with = |free: u64| match decide(
            &CardFigures {
                kv_credit: credit,
                ..figures(free)
            },
            64 * GIB,
        ) {
            CardVerdict::Short(short) => short.slots,
            other => panic!("{other:?}"),
        };
        let per_slot = 1_769_472u64 * 40;
        let gained = (with(19_000_000_000) - without(19_000_000_000)) as u64;
        assert!(
            gained * per_slot <= credit + per_slot && (gained + 1) * per_slot > credit,
            "{gained} slots for {credit} bytes"
        );
        assert!(gained >= 8, "{gained}");
        let floor = CardFigures {
            after_load_floor: 8 * GIB,
            ..figures(0)
        };
        assert_eq!(floor.needed_with_credit(credit), floor.needed());
        assert!(matches!(
            decide(
                &CardFigures {
                    kv_credit: credit,
                    ..figures(5_805_441_024)
                },
                64 * GIB
            ),
            CardVerdict::Short(_)
        ));
    }

    #[test]
    fn the_idle_part_is_charged_to_the_planner_even_for_one_session() {
        let minimum = 3_253_406_976 + 566_231_040;
        let one = |free: u64| CardFigures {
            session_part_bytes: 95 << 20,
            sessions: 1,
            ..figures(free)
        };
        assert!(matches!(
            decide(&one(minimum + (95 << 20)), 64 * GIB),
            CardVerdict::Short(_)
        ));
        assert!(matches!(
            decide(&one(minimum + (95 << 20) - 1), 64 * GIB),
            CardVerdict::Refused { .. }
        ));
    }

    fn tiered_need(figures: &CardFigures, slots: usize, tiered_headroom: u64) -> u64 {
        let non_expert = figures.tensors - figures.expert_bytes + figures.kv_cache + figures.work;
        non_expert + tiered_headroom + slots as u64 * figures.slot_bytes * figures.layers as u64
    }

    #[test]
    fn the_ladder_promises_only_slots_the_tiered_admission_keeps_its_headroom_for() {
        let mut over_promised = 0;
        for free in (6u64..=12).flat_map(|gib| (0..8).map(move |step| gib * GIB + step * (GIB / 8)))
        {
            let resident = CardFigures {
                headroom: 256 << 20,
                tiered_headroom: 256 << 20,
                ..figures(free)
            };
            if let CardVerdict::Short(short) = decide(&resident, 64 * GIB) {
                over_promised += usize::from(tiered_need(&resident, short.slots, GIB) > free);
            }
            let told = CardFigures {
                tiered_headroom: GIB,
                ..resident
            };
            if let CardVerdict::Short(short) = decide(&told, 64 * GIB) {
                assert!(tiered_need(&told, short.slots, GIB) <= free, "{free}");
            }
        }
        assert!(
            over_promised > 0,
            "the old inputs promised slots the admission refuses"
        );
    }
}
