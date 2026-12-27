//! The disk tier's logic, without any family: a slot is memory, the cache is a real one in a
//! scratch directory, and an entry is three small objects.
use super::super::FamilyContract;
use super::super::{LoadIdentity, ObjectRole, spill_candidates};
use super::*;

const OBJECT: usize = 8192;

struct Memory(Vec<u8>);

impl SlotBytes for Memory {
    fn read(&self, at: usize, out: &mut [u8]) -> Result<(), EngError> {
        let end = at + out.len();
        if end > self.0.len() {
            return Err(EngError::BadRequest("read past the slot".into()));
        }
        out.copy_from_slice(&self.0[at..end]);
        Ok(())
    }
}

fn shape_of(_positions: usize) -> Result<SlabLayout, EngError> {
    Ok(SlabLayout {
        roles: vec![
            ObjectRole::FixedState { kind: "deltanet" },
            ObjectRole::Pages,
            ObjectRole::Pages,
        ],
        objects: (0..3)
            .map(|at| {
                vec![Run {
                    slab: at * OBJECT,
                    bytes: OBJECT,
                }]
            })
            .collect(),
    })
}

fn load() -> LoadIdentity {
    LoadIdentity::unscoped(
        "w",
        "t",
        "p",
        "steps",
        "l",
        FamilyContract {
            adapter: "test",
            backend: "host",
            snapshot_schema: "test.state.v1",
            payload_abi: "test.payload.v1",
            position_policy: "absolute",
            render_mode: "chat",
        },
    )
}

fn tier(dir: &std::path::Path) -> DiskTier {
    let (cache, _) =
        super::super::with_test_probe_rate(super::super::HEALTHY_TEST_PROBE_RATE_BPS, || {
            KvDisk::open(&dir.join("cache"), 1 << 30, &load())
        })
        .unwrap();
    DiskTier::new("test engine", cache, 2)
}

fn key(len: usize, seed: u32) -> Vec<u32> {
    (0..len as u32)
        .map(|at| at.wrapping_mul(31).wrapping_add(seed))
        .collect()
}

fn held(key: Vec<u32>, capture: Capture, reason: Reason, seed: u8) -> Held {
    let bytes: Vec<u8> = (0..3 * OBJECT)
        .map(|at| {
            (at as u8)
                .wrapping_mul(13)
                .wrapping_add(seed)
                .wrapping_add(((at / OBJECT) as u8).wrapping_mul(41))
        })
        .collect();
    Held {
        reason,
        slot: Rc::new(Memory(bytes)),
        positions: key.len() - 1,
        key,
        capture,
        bytes: (3 * OBJECT) as u64,
        reused_objects: Vec::new(),
        tenant_scope: None,
    }
}

fn pump_until_idle(tier: &mut DiskTier) {
    let began = Instant::now();
    while tier.pending() {
        tier.pump(&shape_of, 1 << 30);
        assert!(
            began.elapsed() < Duration::from_secs(240),
            "the writer stalls"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn a_spill_queue_drops_a_dead_tip_and_a_periodic_entry_before_a_live_tip() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    let base = key(1_100, 1);
    let mut longer = base.clone();
    longer.extend(key(300, 9));
    tier.enqueue(held(key(1_100, 5), Capture::Periodic, Reason::Watermark, 1));
    tier.enqueue(held(base.clone(), Capture::Tip, Reason::Watermark, 2));
    // The same offer twice changes nothing.
    tier.enqueue(held(base.clone(), Capture::Tip, Reason::Watermark, 2));
    assert_eq!(tier.queued.len(), 2);
    // A longer tip of the conversation kills the shorter one waiting.
    tier.enqueue(held(longer.clone(), Capture::Tip, Reason::Watermark, 3));
    assert_eq!(tier.queued.len(), 2);
    assert!(tier.queued.iter().all(|held| held.key != base));
    // A full queue gives up its periodic entry for a tip, and counts it.
    tier.enqueue(held(key(1_100, 7), Capture::Tip, Reason::Watermark, 4));
    assert_eq!(
        tier.queued
            .iter()
            .filter(|held| held.capture == Capture::Tip)
            .count(),
        2
    );
    assert_eq!(tier.counters.dropped, 1);
    // A periodic offer finds only tips waiting and is itself dropped.
    tier.enqueue(held(key(1_100, 8), Capture::Periodic, Reason::Watermark, 5));
    assert_eq!(tier.counters.dropped, 2);
    assert_eq!(tier.queued.len(), 2);
}

#[test]
fn an_entry_already_on_disk_is_not_offered_again() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    let stored = key(1_100, 3);
    tier.enqueue(held(stored.clone(), Capture::Tip, Reason::Watermark, 1));
    pump_until_idle(&mut tier);
    assert_eq!(tier.counters.watermark.entries, 1);
    tier.enqueue(held(stored, Capture::Tip, Reason::Watermark, 1));
    assert!(tier.queued.is_empty());
}

#[test]
fn tips_are_copied_before_periodic_entries() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    tier.enqueue(held(key(1_100, 1), Capture::Periodic, Reason::Watermark, 1));
    tier.enqueue(held(key(1_100, 2), Capture::Tip, Reason::Watermark, 2));
    tier.pump(&shape_of, 1);
    let copying = tier.copying.as_ref().expect("a copy has begun");
    assert_eq!(copying.held.capture, Capture::Tip);
    pump_until_idle(&mut tier);
    assert_eq!(tier.counters.watermark.entries, 2);
}

#[test]
fn the_watermark_decides_how_many_entries_leave_the_disk_alone() {
    // Below the watermark nothing is offered; the tier holds no entry and writes none.
    for stored in 0..watermark(2) {
        assert_eq!(spill_candidates(stored, 2), 0, "{stored} entries");
    }
    assert!(spill_candidates(watermark(2), 2) >= 1);
}

#[test]
fn a_drain_writes_only_the_tips_and_reports_them_as_a_stop() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    tier.enqueue(held(key(1_100, 1), Capture::Periodic, Reason::Watermark, 1));
    let tips = vec![
        held(key(1_200, 2), Capture::Tip, Reason::Stop, 2),
        held(key(1_300, 3), Capture::Tip, Reason::Stop, 3),
    ];
    let hurry = AtomicBool::new(false);
    tier.drain(tips, 4, &shape_of, &hurry, &|_, _| Duration::from_secs(240));
    assert!(!tier.pending());
    assert_eq!(tier.counters.stop.entries, 2);
    assert_eq!(tier.counters.watermark.entries, 0);
    assert_eq!(tier.cache.entry_count(), 2);
}

#[test]
fn a_drain_gives_up_at_its_bound_and_at_a_second_signal() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    let hurry = AtomicBool::new(false);
    let tips = vec![held(key(1_200, 2), Capture::Tip, Reason::Stop, 2)];
    tier.drain(tips, 0, &shape_of, &hurry, &|_, _| Duration::ZERO);
    assert!(tier.pending(), "a zero bound writes nothing");
    assert_eq!(tier.counters.stop.entries, 0);

    let mut tier2 = self::tier(&dir.path().join("second"));
    let hurried = AtomicBool::new(true);
    let began = Instant::now();
    let tips = vec![held(key(1_200, 4), Capture::Tip, Reason::Stop, 4)];
    tier2.drain(tips, 0, &shape_of, &hurried, &|_, _| {
        Duration::from_secs(300)
    });
    assert!(
        began.elapsed() < Duration::from_secs(5),
        "a hurry ends a 300 s wait at once"
    );
    assert_eq!(tier2.counters.stop.entries, 0);
}

#[test]
fn slots_are_freed_for_a_save_only_when_none_is_free() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    tier.enqueue(held(key(1_100, 1), Capture::Periodic, Reason::Watermark, 1));
    tier.enqueue(held(key(1_100, 2), Capture::Tip, Reason::Watermark, 2));
    assert_eq!(tier.drop_spills_for_slots(1, "a save"), 0);
    assert_eq!(tier.queued.len(), 2);
    assert_eq!(tier.drop_spills_for_slots(0, "a restore"), 2);
    assert!(tier.queued.is_empty());
    assert_eq!(tier.counters.dropped, 2);
}

#[test]
fn repeated_write_failures_pause_the_tier_and_it_resumes_later() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    let now = Instant::now();
    tier.enqueue(held(key(1_100, 1), Capture::Tip, Reason::Watermark, 1));
    for _ in 0..WRITE_FAILURES_BEFORE_PAUSE {
        tier.note_failure(now);
    }
    assert!(tier.queued.is_empty(), "the waiting spill is dropped");
    let report = restore_report(Some(&mut tier), 0, None, PrefixSource::Pinned);
    assert_eq!(
        (report.disk_failed, report.disk_dropped),
        (WRITE_FAILURES_BEFORE_PAUSE, 1),
        "the request log counts the failed writes and the dropped spill"
    );
    assert!(tier.paused(now));
    tier.enqueue(held(key(1_100, 2), Capture::Tip, Reason::Watermark, 2));
    assert!(tier.queued.is_empty(), "a paused tier takes nothing");
    assert!(!tier.paused(now + WRITE_PAUSE + Duration::from_secs(1)));
    assert_eq!(tier.failures, 0);
    tier.enqueue(held(key(1_100, 3), Capture::Tip, Reason::Watermark, 3));
    assert_eq!(tier.queued.len(), 1);
}

#[test]
fn a_damaged_entry_is_a_removed_miss_and_the_next_lookup_finds_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    let stored = key(1_100, 3);
    tier.enqueue(held(stored.clone(), Capture::Tip, Reason::Watermark, 6));
    pump_until_idle(&mut tier);
    let mut prompt = stored.clone();
    prompt.extend(key(40, 77));
    // A clean read hands back the bytes the slot held.
    let candidate = tier.cache.lookup(&prompt).expect("the entry is stored");
    let shape = shape_of(1_099).unwrap();
    let mut placed = vec![0u8; 3 * OBJECT];
    let stats = tier
        .read_into(&candidate, &prompt, &shape, &mut |slab, part| {
            placed[slab..slab + part.len()].copy_from_slice(part);
            Ok(())
        })
        .unwrap();
    assert_eq!(stats.bytes, (3 * OBJECT) as u64);
    let expected = held(stored.clone(), Capture::Tip, Reason::Watermark, 6);
    let mut original = vec![0u8; 3 * OBJECT];
    expected.slot.read(0, &mut original).unwrap();
    assert_eq!(placed, original);
    // A flipped byte is a miss that removes the entry; the prompt is then a cold prefill.
    let path = std::fs::read_dir(dir.path().join("cache").join("objects"))
        .unwrap()
        .next()
        .expect("an object is stored")
        .unwrap()
        .path();
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    use std::os::unix::fs::FileExt;
    let mut byte = [0u8];
    file.read_exact_at(&mut byte, 100).unwrap();
    file.write_all_at(&[byte[0] ^ 0x10], 100).unwrap();
    drop(file);
    let candidate = tier.cache.lookup(&prompt).expect("still indexed");
    let removed = tier
        .read_into(&candidate, &prompt, &shape, &mut |_, _| Ok(()))
        .unwrap_err();
    assert!(removed);
    assert_eq!(tier.counters.missed, 1);
    let report = restore_report(Some(&mut tier), 0, None, PrefixSource::Pinned);
    assert_eq!(report.disk_missed, 1, "the request log counts the miss");
    assert!(tier.cache.lookup(&prompt).is_none());
}

#[test]
fn the_start_line_names_the_directory_the_privacy_and_the_wait() {
    let resolved = Resolved {
        dir: "/var/cache/fifi/kv".into(),
        quota_bytes: 64 << 30,
        host_bytes: None,
    };
    let report = OpenReport::default();
    let line = start_line("test engine", &resolved, "default", &report, 4);
    for needle in [
        "/var/cache/fifi/kv",
        "exact token lists",
        "kv_cache.enabled false",
        "FIFI_KV_CACHE=0",
        "a second stop signal ends the wait",
        "up to 300 s",
    ] {
        assert!(line.contains(needle), "{needle}: {line}");
    }
}

#[test]
fn spill_picks_offer_the_oldest_entries_and_skip_a_tip_that_a_longer_tip_extends() {
    let base = key(1_100, 1);
    let mut longer = base.clone();
    longer.extend(key(300, 9));
    let other = key(1_100, 5);
    // Oldest first: a tip, an unrelated block entry, the same conversation's longer tip.
    let entries = [
        Stored {
            key: &base,
            tip: true,
            tenant_scope: None,
        },
        Stored {
            key: &other,
            tip: false,
            tenant_scope: None,
        },
        Stored {
            key: &longer,
            tip: true,
            tenant_scope: None,
        },
    ];
    // Two to offer: the first is dead (its conversation continued), so only the block entry.
    assert_eq!(spill_picks(&entries, 2), vec![1]);
    assert_eq!(spill_picks(&entries, 3), vec![1, 2]);
    assert_eq!(spill_picks(&entries, 0), Vec::<usize>::new());
    // A block entry is never dead, whatever extends it.
    let block_then_tip = [
        Stored {
            key: &base,
            tip: false,
            tenant_scope: None,
        },
        Stored {
            key: &longer,
            tip: true,
            tenant_scope: None,
        },
    ];
    assert_eq!(spill_picks(&block_then_tip, 2), vec![0, 1]);
    // A longer tip under a different tenant never eclipses another tenant's shorter tip.
    let cross_tenant = [
        Stored {
            key: &base,
            tip: true,
            tenant_scope: Some("tenant:alpha"),
        },
        Stored {
            key: &longer,
            tip: true,
            tenant_scope: Some("tenant:beta"),
        },
    ];
    assert_eq!(spill_picks(&cross_tenant, 2), vec![0, 1]);
}

#[test]
fn stop_picks_are_the_live_tips_newest_first() {
    let base = key(1_100, 1);
    let mut longer = base.clone();
    longer.extend(key(300, 9));
    let other = key(1_200, 5);
    let block = key(1_100, 7);
    let entries = [
        Stored {
            key: &base,
            tip: true,
            tenant_scope: None,
        },
        Stored {
            key: &block,
            tip: false,
            tenant_scope: None,
        },
        Stored {
            key: &other,
            tip: true,
            tenant_scope: None,
        },
        Stored {
            key: &longer,
            tip: true,
            tenant_scope: None,
        },
    ];
    // The dead tip and the block entry stay in memory; the newest tip goes first.
    assert_eq!(stop_picks(&entries), vec![3, 2]);
    assert_eq!(stop_picks(&[]), Vec::<usize>::new());
    // Different tenant scopes remain independently live on graceful stop.
    let cross_tenant = [
        Stored {
            key: &base,
            tip: true,
            tenant_scope: Some("tenant:alpha"),
        },
        Stored {
            key: &longer,
            tip: true,
            tenant_scope: Some("tenant:beta"),
        },
    ];
    assert_eq!(stop_picks(&cross_tenant), vec![1, 0]);
}

#[test]
fn spill_and_stop_picks_handle_duplicates_empty_scopes_and_mixed_chains() {
    let a = key(10, 1);
    let mut ab = a.clone();
    ab.extend(key(5, 2));
    let mut abc = ab.clone();
    abc.extend(key(5, 3));
    // Duplicate `a` under None and Some("") normalize to the same scope; duplicate `ab` stays
    // live only when no strictly longer tip covers it.
    let entries = [
        Stored {
            key: &a,
            tip: true,
            tenant_scope: None,
        },
        Stored {
            key: &a,
            tip: true,
            tenant_scope: Some(""),
        },
        Stored {
            key: &ab,
            tip: true,
            tenant_scope: None,
        },
        Stored {
            key: &ab,
            tip: true,
            tenant_scope: Some(""),
        },
        Stored {
            key: &ab,
            tip: false,
            tenant_scope: None,
        },
        Stored {
            key: &abc,
            tip: true,
            tenant_scope: Some("other"),
        },
    ];
    assert_eq!(spill_picks(&entries, entries.len()), vec![2, 3, 4, 5]);
    assert_eq!(stop_picks(&entries), vec![5, 3, 2]);
    let arc_keys: Vec<std::sync::Arc<[u32]>> = entries
        .iter()
        .map(|e| std::sync::Arc::from(e.key))
        .collect();
    let shared_entries: Vec<SharedStored<'_>> = entries
        .iter()
        .zip(&arc_keys)
        .map(|(e, k)| SharedStored {
            key: k,
            tip: e.tip,
            tenant_scope: e.tenant_scope,
        })
        .collect();
    assert_eq!(
        spill_picks_shared(&shared_entries, entries.len()),
        vec![2, 3, 4, 5]
    );
    assert_eq!(stop_picks_shared(&shared_entries), vec![5, 3, 2]);
    assert_eq!(spill_picks_shared(&shared_entries, 0), Vec::<usize>::new());
    assert_eq!(spill_picks_shared(&shared_entries, 100), vec![2, 3, 4, 5]);
    assert_eq!(spill_picks_shared(&shared_entries, 2), Vec::<usize>::new());
}

#[test]
fn memory_is_short_only_when_the_host_cannot_fund_another_entry_above_the_reserve() {
    let gib = 1u64 << 30;
    assert!(!host_memory_is_short(Some(40 * gib), gib, 2 * gib));
    assert!(!host_memory_is_short(Some(3 * gib), gib, 2 * gib));
    assert!(host_memory_is_short(Some(3 * gib - 1), gib, 2 * gib));
    // A host that cannot be read counts as short: no entry is lost for lack of a look.
    assert!(host_memory_is_short(None, gib, 2 * gib));
}

#[test]
fn a_restore_retries_only_while_the_entry_it_tried_was_damaged() {
    let mut tries = 0;
    assert_eq!(
        retry_while_removed(3, || {
            tries += 1;
            tries < 3
        }),
        3
    );
    // The first lookup that finds nothing or restores ends it.
    assert_eq!(retry_while_removed(3, || false), 1);
    // Three damaged entries in a row end at the limit, not after it.
    let mut damaged = 0;
    assert_eq!(
        retry_while_removed(3, || {
            damaged += 1;
            true
        }),
        3
    );
    assert_eq!(damaged, 3);
}

#[test]
fn a_stop_longer_than_a_service_managers_timeout_says_so() {
    assert_eq!(stop_timeout_note(Duration::from_secs(9)), "");
    let docker = stop_timeout_note(Duration::from_secs(30));
    assert!(
        docker.contains("Docker") && !docker.contains("systemd"),
        "{docker}"
    );
    let both = stop_timeout_note(Duration::from_secs(200));
    assert!(
        both.contains("Docker") && both.contains("systemd"),
        "{both}"
    );
}

#[test]
fn the_drain_names_its_rate_and_where_it_came_from() {
    // Captured stderr is not available to a unit test; the rate the line is built from is: a
    // fresh cache has only the probe's.
    let dir = tempfile::tempdir().unwrap();
    let tier = tier(dir.path());
    let (rate, source) = tier.cache.write_rate();
    assert_eq!(source, crate::family::kv_disk::RateSource::Probe);
    assert!(rate > 0.0 && source.describe().contains("probe"));
}

#[test]
fn anti_thrash_skips_high_overlap_spills_and_keeps_progress_and_stop_tips() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    let base = key(10_000, 3);
    tier.enqueue(held(base.clone(), Capture::Tip, Reason::Watermark, 1));
    pump_until_idle(&mut tier);
    assert_eq!(tier.counters.saved, 1);

    // A periodic spill extending `base` by only 5% (95% overlap >= 90% threshold) is throttled.
    let mut periodic_ext = base.clone();
    periodic_ext.extend(key(500, 9));
    tier.enqueue(held(periodic_ext, Capture::Periodic, Reason::Watermark, 2));
    assert!(tier.queued.is_empty());
    assert_eq!(tier.counters.throttled, 1);

    // A tiny-delta multi-turn Tip (< 512 new tokens and >= 95% overlap) under background Budget
    // spill is throttled to prevent per-turn write amplification.
    let mut tip_tiny = base.clone();
    tip_tiny.extend(key(128, 10));
    tier.enqueue(held(tip_tiny.clone(), Capture::Tip, Reason::Budget, 3));
    assert!(tier.queued.is_empty());
    assert_eq!(tier.counters.throttled, 2);

    // Graceful stop (`Reason::Stop`) is never throttled even for a tiny-delta Tip.
    tier.enqueue(held(tip_tiny, Capture::Tip, Reason::Stop, 4));
    assert_eq!(tier.queued.len(), 1);
    pump_until_idle(&mut tier);
    assert_eq!(tier.counters.saved, 2);

    // A Tip with >= 512 new tokens of forward progress IS admitted under background spill.
    let mut tip_progress = base.clone();
    tip_progress.extend(key(600, 11));
    tier.enqueue(held(tip_progress, Capture::Tip, Reason::Watermark, 5));
    assert_eq!(tier.queued.len(), 1);
    pump_until_idle(&mut tier);
    assert_eq!(tier.counters.saved, 3);
}

#[test]
fn anti_thrash_eviction_storm_triggers_cooldown_and_blocks_background_spills() {
    let dir = tempfile::tempdir().unwrap();
    // Tight quota (~64 KiB = room for ~1-2 entries of ~30 KiB each incl. manifest/envelopes)
    // triggers evictions on every new distinct entry written after the first 1-2.
    let (cache, _) =
        super::super::with_test_probe_rate(super::super::HEALTHY_TEST_PROBE_RATE_BPS, || {
            KvDisk::open(&dir.path().join("tight"), 64 * 1024, &load())
        })
        .unwrap();
    let mut tier = DiskTier::new("tight engine", cache, 2);
    // Write up to 8 distinct entries -> causes >= 4 evictions and > quota/2 bytes written in < 60 s.
    for seed in 1u32..=8 {
        tier.enqueue(held(
            key(1_100, seed * 17),
            Capture::Tip,
            Reason::Watermark,
            seed as u8,
        ));
        pump_until_idle(&mut tier);
        if tier.thrash.in_cooldown(Instant::now()) {
            break;
        }
    }
    assert!(
        tier.thrash.in_cooldown(Instant::now()),
        "repeated quota evictions must engage anti-thrash cooldown; evicted={}, saved={}",
        tier.cache.evicted(),
        tier.counters.saved
    );
    let throttled_before = tier.counters.throttled;
    // Background Watermark spills are refused during cooldown.
    tier.enqueue(held(key(1_100, 999), Capture::Tip, Reason::Watermark, 99));
    assert!(tier.queued.is_empty());
    assert_eq!(tier.counters.throttled, throttled_before + 1);
    // While in cooldown, default-enable health reports false.
    assert!(!tier.is_healthy_for_default_enable());
}

#[test]
fn anti_thrash_high_quota_occupancy_drops_periodic_spills_only() {
    let dir = tempfile::tempdir().unwrap();
    // Measure exact committed on-disk footprint of one entry, then open a cache sized so 2 entries
    // fit comfortably under the per-write reservation bound while occupying ~80% (>= 75% threshold).
    let measure_dir = dir.path().join("measure");
    let entry_bytes = {
        let (cache, _) =
            super::super::with_test_probe_rate(super::super::HEALTHY_TEST_PROBE_RATE_BPS, || {
                KvDisk::open(&measure_dir, 1 << 20, &load())
            })
            .unwrap();
        let mut t = DiskTier::new("measure", cache, 2);
        t.enqueue(held(key(1_100, 1), Capture::Tip, Reason::Watermark, 1));
        pump_until_idle(&mut t);
        t.cache.used_bytes()
    };
    assert!(entry_bytes > 0);
    let tight_quota = entry_bytes * 2 + entry_bytes / 2;
    let (cache, _) =
        super::super::with_test_probe_rate(super::super::HEALTHY_TEST_PROBE_RATE_BPS, || {
            KvDisk::open(&dir.path().join("full"), tight_quota, &load())
        })
        .unwrap();
    let mut tier = DiskTier::new("full engine", cache, 2);
    tier.enqueue(held(key(1_100, 1), Capture::Tip, Reason::Watermark, 1));
    pump_until_idle(&mut tier);
    tier.enqueue(held(key(1_100, 11), Capture::Tip, Reason::Watermark, 11));
    pump_until_idle(&mut tier);
    assert!(
        tier.cache.used_bytes() * 4 >= tier.cache.quota_bytes() * 3,
        "used={} quota={}",
        tier.cache.used_bytes(),
        tier.cache.quota_bytes()
    );

    // Periodic background spill is throttled at >= 75% quota.
    tier.enqueue(held(key(1_100, 2), Capture::Periodic, Reason::Watermark, 2));
    assert!(tier.queued.is_empty());
    assert_eq!(tier.counters.throttled, 1);

    // Tip spill is still admitted.
    tier.enqueue(held(key(1_100, 3), Capture::Tip, Reason::Watermark, 3));
    assert_eq!(tier.queued.len(), 1);
}

#[test]
fn recent_hits_preserve_distinct_concurrent_disk_restores() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    tier.record_hit(Hit {
        key_len: 33_000,
        bytes: 100,
        ms: 10.0,
    });
    tier.record_hit(Hit {
        key_len: 66_000,
        bytes: 200,
        ms: 20.0,
    });
    let h1 = tier.take_hit(33_000).expect("33K hit preserved");
    let h2 = tier.take_hit(66_000).expect("66K hit preserved");
    assert_eq!(h1.bytes, 100);
    assert_eq!(h2.bytes, 200);
    assert!(tier.take_hit(33_000).is_none());
}

#[test]
fn slow_disk_probe_throttles_periodic_only_while_healthy_probe_admits_all_and_reports_health() {
    use super::super::{
        CONCURRENT_READ_RATE_FLOOR, HEALTHY_TEST_PROBE_RATE_BPS, with_test_probe_rate,
    };
    use super::{HEALTHY_DEFAULT_PROBE_FLOOR_BPS, SLOW_DISK_PERIODIC_FLOOR_BPS};

    // 1. Sub-50 MiB/s probe throttles background Periodic spills (the failure mode under
    //    ambient disk contention) while still admitting Watermark Tips and marking drive unhealthy.
    let dir_slow = tempfile::tempdir().unwrap();
    let (cache_slow, _) = with_test_probe_rate(SLOW_DISK_PERIODIC_FLOOR_BPS - 1.0, || {
        KvDisk::open(&dir_slow.path().join("cache"), 1 << 30, &load())
    })
    .unwrap();
    let mut slow_tier = DiskTier::new("slow engine", cache_slow, 2);
    assert!(!slow_tier.is_healthy_for_default_enable());
    assert_eq!(slow_tier.cache.max_concurrent_async_reads(), 1);
    slow_tier.enqueue(held(key(1_100, 1), Capture::Periodic, Reason::Watermark, 1));
    assert!(slow_tier.queued.is_empty());
    assert_eq!(slow_tier.counters.throttled, 1);
    slow_tier.enqueue(held(key(1_100, 2), Capture::Tip, Reason::Watermark, 2));
    assert_eq!(slow_tier.queued.len(), 1);

    // 2. Between 50 MiB/s and 100 MiB/s: Periodic spills run, default-on health remains false.
    let dir_mid = tempfile::tempdir().unwrap();
    let (cache_mid, _) = with_test_probe_rate(HEALTHY_DEFAULT_PROBE_FLOOR_BPS - 1.0, || {
        KvDisk::open(&dir_mid.path().join("cache"), 1 << 30, &load())
    })
    .unwrap();
    let mut mid_tier = DiskTier::new("mid engine", cache_mid, 2);
    assert!(!mid_tier.is_healthy_for_default_enable());
    assert_eq!(mid_tier.cache.max_concurrent_async_reads(), 1);
    mid_tier.enqueue(held(key(1_100, 3), Capture::Periodic, Reason::Watermark, 3));
    assert_eq!(mid_tier.queued.len(), 1);

    // 3. Concurrent-read threshold boundary (250 MiB/s) & full healthy test rate (500 MiB/s).
    let dir_sub_read = tempfile::tempdir().unwrap();
    let (cache_sub_read, _) = with_test_probe_rate(CONCURRENT_READ_RATE_FLOOR - 1.0, || {
        KvDisk::open(&dir_sub_read.path().join("cache"), 1 << 30, &load())
    })
    .unwrap();
    let mut sub_read_tier = DiskTier::new("sub-read engine", cache_sub_read, 2);
    assert!(sub_read_tier.is_healthy_for_default_enable());
    assert_eq!(sub_read_tier.cache.max_concurrent_async_reads(), 1);

    let dir_fast = tempfile::tempdir().unwrap();
    let (cache_fast, _) = with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        KvDisk::open(&dir_fast.path().join("cache"), 1 << 30, &load())
    })
    .unwrap();
    let mut fast_tier = DiskTier::new("fast engine", cache_fast, 2);
    assert!(fast_tier.is_healthy_for_default_enable());
    assert_eq!(fast_tier.cache.max_concurrent_async_reads(), 2);
    fast_tier.enqueue(held(key(1_100, 4), Capture::Periodic, Reason::Watermark, 4));
    assert_eq!(fast_tier.queued.len(), 1);
}

#[test]
fn with_test_probe_rate_restores_previous_value_even_on_panic() {
    use super::super::{TEST_PROBE_RATE, with_test_probe_rate};
    assert_eq!(TEST_PROBE_RATE.with(|cell| cell.get()), None);
    let panicked = std::panic::catch_unwind(|| {
        with_test_probe_rate(123.0 * 1024.0 * 1024.0, || {
            assert!(TEST_PROBE_RATE.with(|cell| cell.get()).is_some());
            panic!("simulated failure inside test closure");
        });
    });
    assert!(panicked.is_err());
    assert_eq!(TEST_PROBE_RATE.with(|cell| cell.get()), None);
}

#[test]
fn finishing_prefix_covers_background_spills_until_publication() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    tier.cache.set_tenant_scope(Some("a"));
    let base = key(10_000, 1);
    assert!(tier.enqueue(held(base.clone(), Capture::Tip, Reason::Watermark, 1)));

    // Hold the writer after the last copy, before the catalog sees the prefix.
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    let writer = std::mem::replace(&mut tier.cache.commands, tx);
    tier.pump(&shape_of, 1024);
    tier.cache.set_tenant_scope(Some("b"));
    let other_copy = tier.longest_covered_prefix_len_in_scope(&base, None, false);
    assert!(!tier.has_scoped(&base, None));
    assert!(tier.has_scoped(&base, Some("a")));
    tier.cache.set_tenant_scope(Some("a"));
    tier.pump(&shape_of, usize::MAX);
    assert_eq!(tier.pending_bytes(), 0);
    assert!(!tier.is_durably_published_in_scope(&base, None));

    let mut next = base;
    next.extend(key(200, 2));
    let offered = tier.enqueue(held(next.clone(), Capture::Tip, Reason::Budget, 2));
    tier.cache.set_tenant_scope(Some("b"));
    assert!(!tier.would_throttle_spill(&next, None, Capture::Tip, Reason::Budget));
    assert!(!tier.would_throttle_spill(&next, Some("a"), Capture::Tip, Reason::Stop));
    let periodic =
        tier.would_throttle_spill(&next, Some("a"), Capture::Periodic, Reason::Watermark);
    tier.cache.set_tenant_scope(Some("a"));
    for command in rx.try_iter() {
        writer.send(command).unwrap();
    }
    tier.cache.commands = writer;
    pump_until_idle(&mut tier);
    assert_eq!(tier.counters.saved, 1, "one publication across handoff");
    assert!(!offered);
    assert!(periodic);
    assert_eq!(other_copy, 0);
}

#[test]
fn anti_thrash_throttles_redundant_spills_behind_inflight_and_queued_prefixes() {
    let dir = tempfile::tempdir().unwrap();
    let mut tier = tier(dir.path());
    let base = key(10_000, 1);

    // 1. Queued Tip covers >= 90% of a Periodic offer -> Periodic is throttled immediately.
    assert!(tier.enqueue(held(base.clone(), Capture::Tip, Reason::Watermark, 1)));
    let mut periodic_near = base.clone();
    periodic_near.extend(key(500, 2));
    assert!(!tier.enqueue(held(periodic_near, Capture::Periodic, Reason::Watermark, 2)));
    assert_eq!(tier.counters.throttled, 1);
    assert_eq!(tier.queued.len(), 1);

    // 2. Queued Tip is still replaced by a longer Tip (even small delta) so only the newest waits.
    let mut tip_ext = base;
    tip_ext.extend(key(200, 3));
    assert!(tier.enqueue(held(tip_ext.clone(), Capture::Tip, Reason::Watermark, 3)));
    assert_eq!(tier.queued.len(), 1);
    assert_eq!(tier.queued[0].key, tip_ext);

    // 3. Once `tip_ext` enters `copying`, a tiny-delta background Tip is throttled (no 2x write),
    //    while another tenant, `Reason::Stop`, and >= 512-token progress still enqueue.
    tier.pump(&shape_of, 1024);
    assert!(tier.copying.is_some());
    assert!(tier.queued.is_empty());

    let mut tip_tiny = tip_ext.clone();
    tip_tiny.extend(key(200, 4));
    assert!(!tier.enqueue(held(tip_tiny.clone(), Capture::Tip, Reason::Budget, 4)));
    assert_eq!(tier.counters.throttled, 2);
    assert!(tier.queued.is_empty());

    let mut other_scope = held(tip_tiny.clone(), Capture::Tip, Reason::Budget, 4);
    other_scope.tenant_scope = Some(std::sync::Arc::from("tenant-b"));
    assert!(tier.enqueue(other_scope));
    assert_eq!(tier.queued.len(), 1);

    assert!(tier.enqueue(held(tip_tiny, Capture::Tip, Reason::Stop, 5)));
    assert_eq!(tier.queued.len(), 2);

    let mut tip_progress = tip_ext;
    tip_progress.extend(key(600, 6));
    assert!(tier.enqueue(held(tip_progress, Capture::Tip, Reason::Watermark, 6)));
    pump_until_idle(&mut tier);
}

#[test]
#[ignore = "release benchmark probe for spill_picks/stop_picks radix scaling"]
fn spill_stop_picks_scale_probe() {
    const SHARED: usize = 4_096;
    const STEP: usize = 4;
    for &n in &[256usize, 512, 1_024] {
        let keys: Vec<Vec<u32>> = (0..n)
            .map(|i| {
                let mut k: Vec<u32> = (0..(SHARED + (i % 64) * STEP) as u32).collect();
                // Split into 16 independent conversation branches sharing the 4,096-token root.
                k[SHARED - 1] = 1_000_000 + (i / 64) as u32;
                k
            })
            .collect();
        let entries: Vec<Stored<'_>> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| Stored {
                key: k.as_slice(),
                tip: true,
                tenant_scope: if i % 2 == 0 {
                    Some("tenant-a")
                } else {
                    Some("tenant-b")
                },
            })
            .collect();
        let arc_keys: Vec<std::sync::Arc<[u32]>> = keys
            .iter()
            .map(|k| std::sync::Arc::from(k.as_slice()))
            .collect();
        let shared_entries: Vec<SharedStored<'_>> = arc_keys
            .iter()
            .enumerate()
            .map(|(i, k)| SharedStored {
                key: k,
                tip: true,
                tenant_scope: if i % 2 == 0 {
                    Some("tenant-a")
                } else {
                    Some("tenant-b")
                },
            })
            .collect();
        let t0 = std::time::Instant::now();
        let spilled = spill_picks(&entries, n);
        let spill_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let t1 = std::time::Instant::now();
        let stopped = stop_picks(&entries);
        let stop_ms = t1.elapsed().as_secs_f64() * 1_000.0;
        let t2 = std::time::Instant::now();
        let spilled_sh = spill_picks_shared(&shared_entries, n);
        let spill_sh_ms = t2.elapsed().as_secs_f64() * 1_000.0;
        let t3 = std::time::Instant::now();
        let stopped_sh = stop_picks_shared(&shared_entries);
        let stop_sh_ms = t3.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(spilled_sh, spilled);
        assert_eq!(stopped_sh, stopped);
        let spill_sum: usize = spilled.iter().copied().sum();
        let stop_sum: usize = stopped.iter().copied().sum();
        println!(
            "n={n} shared={SHARED} spill_len={} spill_sum={spill_sum} spill_ms={spill_ms:.3} spill_sh_ms={spill_sh_ms:.3} \
             stop_len={} stop_sum={stop_sum} stop_ms={stop_ms:.3} stop_sh_ms={stop_sh_ms:.3}",
            spilled.len(),
            stopped.len()
        );
    }
}

#[test]
fn start_line_reports_scoped_entries_separately_from_other_loads() {
    let resolved = Resolved {
        dir: "/var/cache/fifi/kv".into(),
        quota_bytes: 64 << 30,
        host_bytes: None,
    };
    let empty = start_line(
        "test engine",
        &resolved,
        "default",
        &OpenReport::default(),
        4,
    );
    assert!(
        !empty.contains("in other scopes of this load"),
        "zero scoped entries must preserve exact wording: {empty}"
    );
    assert!(empty.contains("0 entries of this load found (0 of other loads,"));

    let scoped_only = OpenReport {
        scoped: 2,
        foreign: 1,
        ..OpenReport::default()
    };
    let line_scoped = start_line("test engine", &resolved, "default", &scoped_only, 4);
    assert!(
        line_scoped.contains(
            "0 entries of this load found (2 in other scopes of this load, 1 of other loads,"
        ),
        "{line_scoped}"
    );

    let combined = OpenReport {
        entries: 1,
        scoped: 1,
        legacy: 3,
        foreign: 0,
        ..OpenReport::default()
    };
    let line_combined = start_line("test engine", &resolved, "default", &combined, 4);
    assert!(
        line_combined.contains(
            "1 entries of this load found (1 in other scopes of this load, 3 legacy migratable, 0 of other loads,"
        ),
        "{line_combined}"
    );
}
