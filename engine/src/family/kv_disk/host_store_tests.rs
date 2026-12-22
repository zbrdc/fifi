//! The host-store adapter with a family of plain byte vectors: a real cache in a scratch
//! directory, a real prefix store, no device.
use super::*;
use crate::family::kv_disk::{FamilyContract, ObjectRole, Run};
use crate::family::session::StoreLimits;

const CELL: usize = 3_000;

#[derive(Clone)]
struct Snap {
    positions: usize,
    data: Rc<Vec<u8>>,
}

/// An entry of `positions` is `positions * 3 * CELL / 3` bytes cut into three objects.
struct Fake;

impl Fake {
    fn bytes_of(positions: usize) -> usize {
        positions * CELL
    }
}

thread_local! {
    /// How many times a spill asked the family to ready a snapshot for a write.
    static PREPARES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl HostFamily for Fake {
    fn prepare(&self, _snapshot: &Snap) -> Result<Option<Rc<dyn SlotBytes>>, EngError> {
        PREPARES.with(|count| count.set(count.get() + 1));
        Ok(None)
    }

    type Snapshot = Snap;
    type Path = u8;
    type Landing = Vec<u8>;

    fn view(&self, snapshot: &Snap) -> Option<SnapshotView> {
        Some(SnapshotView {
            positions: snapshot.positions,
            bytes: snapshot.data.len() as u64,
            slot: Rc::clone(&snapshot.data) as Rc<dyn SlotBytes>,
        })
    }
    fn layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        if positions > 4_000 {
            return Err(EngError::BadRequest("longer than the capacity".into()));
        }
        let third = Self::bytes_of(positions) / 3;
        Ok(SlabLayout {
            objects: (0..3)
                .map(|at| {
                    vec![Run {
                        slab: at * third,
                        bytes: third,
                    }]
                })
                .collect(),
            roles: vec![
                ObjectRole::FixedState { kind: "deltanet" },
                ObjectRole::Pages,
                ObjectRole::Pages,
            ],
        })
    }
    fn begin_landing(
        &mut self,
        _tier: &mut DiskTier,
        _positions: usize,
        layout: &SlabLayout,
    ) -> Result<Vec<u8>, EngError> {
        vec_landing("fake", layout, None)
    }
    fn place(&self, landing: &mut Vec<u8>, slab: usize, part: &[u8]) -> Result<(), EngError> {
        place_in_vec(landing, slab, part)
    }
    fn finish_landing(&mut self, landing: Vec<u8>, positions: usize) -> Result<Snap, EngError> {
        Ok(Snap {
            positions,
            data: Rc::new(landing),
        })
    }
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

fn key(len: usize, seed: u32) -> Vec<u32> {
    (0..len as u32)
        .map(|at| at.wrapping_mul(31).wrapping_add(seed))
        .collect()
}

fn snap(positions: usize, seed: u8) -> Snap {
    Snap {
        positions,
        data: Rc::new(
            (0..Fake::bytes_of(positions))
                .map(|at| (at as u8).wrapping_mul(7).wrapping_add(seed))
                .collect(),
        ),
    }
}

fn store(entries: usize) -> PrefixStore<Snap, u8> {
    PrefixStore::with_limits(StoreLimits { roots: 0, entries })
}

/// A stop that waits as long as the disk needs: the tests run beside others that write gigabytes.
const PATIENT: fn(u64, Option<f64>) -> std::time::Duration =
    |_, _| std::time::Duration::from_secs(300);

fn open(dir: &std::path::Path, retained: usize) -> HostStoreDisk {
    use crate::family::kv_disk::{HEALTHY_TEST_PROBE_RATE_BPS, with_test_probe_rate};
    let resolved = Resolved {
        dir: dir.join("cache"),
        quota_bytes: 1 << 30,
        host_bytes: None,
    };
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        HostStoreDisk::open("fake", &resolved, "test", &load(), retained)
    })
    .expect("the tier opens")
}

fn pump_until_idle(disk: &mut HostStoreDisk) {
    let began = Instant::now();
    while disk.pending() {
        disk.pump(&Fake);
        assert!(began.elapsed().as_secs() < 240, "the writer stalls");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

fn put(store: &mut PrefixStore<Snap, u8>, positions: usize, seed: u32, kind: SaveKind) -> Vec<u32> {
    let key = key(positions + 1, seed);
    let pending = *key.last().unwrap();
    assert!(
        store
            .save_loaded(&key, pending, 0u8, kind, snap(positions, seed as u8))
            .unwrap()
    );
    key
}

#[test]
fn scoped_landing_bytes_mut_bypasses_place_and_falls_back_when_none() {
    use std::cell::RefCell;
    struct ScopedFamily {
        places: std::cell::Cell<usize>,
    }
    impl HostFamily for ScopedFamily {
        type Snapshot = Snap;
        type Path = u8;
        type Landing = RefCell<Vec<u8>>;
        fn view(&self, snapshot: &Snap) -> Option<SnapshotView> {
            Fake.view(snapshot)
        }
        fn layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
            Fake.layout(positions)
        }
        fn begin_landing(
            &mut self,
            _tier: &mut DiskTier,
            _positions: usize,
            layout: &SlabLayout,
        ) -> Result<RefCell<Vec<u8>>, EngError> {
            vec_landing("scoped", layout, None).map(RefCell::new)
        }
        fn place(
            &self,
            landing: &mut RefCell<Vec<u8>>,
            slab: usize,
            part: &[u8],
        ) -> Result<(), EngError> {
            self.places.set(self.places.get() + 1);
            place_in_vec(&mut landing.borrow_mut(), slab, part)
        }
        fn with_landing_bytes_mut<R>(
            landing: &mut RefCell<Vec<u8>>,
            read: impl FnOnce(&mut [u8]) -> R,
        ) -> Option<R> {
            if SCOPED_ENABLED.with(std::cell::Cell::get) {
                SCOPED_CALLS.with(|c| c.set(c.get() + 1));
                let mut guard = landing.try_borrow_mut().ok()?;
                Some(read(guard.as_mut_slice()))
            } else {
                None
            }
        }
        fn finish_landing(
            &mut self,
            landing: RefCell<Vec<u8>>,
            positions: usize,
        ) -> Result<Snap, EngError> {
            Fake.finish_landing(landing.into_inner(), positions)
        }
    }
    thread_local! {
        static SCOPED_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
        static SCOPED_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    let dir = tempfile::tempdir().unwrap();
    let mut disk = open(dir.path(), 1);
    let mut ram = store(1);
    let saved_key = put(&mut ram, 1_500, 42, SaveKind::Tip);
    let expected = ram.snapshot_for(&saved_key, &0u8).unwrap();
    disk.drain_within(&Fake, &ram, &PATIENT);
    assert_eq!(disk.tier.cache.entry_count(), 1);
    let mut prompt = saved_key.clone();
    prompt.push(7);

    // Enabled: reads directly via `with_landing_bytes_mut`, never calling `place`.
    SCOPED_ENABLED.with(|f| f.set(true));
    SCOPED_CALLS.with(|c| c.set(0));
    let mut fam_direct = ScopedFamily {
        places: std::cell::Cell::new(0),
    };
    let mut dst_direct = store(1);
    disk.promote(&mut fam_direct, &mut dst_direct, &0u8, &prompt);
    assert_eq!(SCOPED_CALLS.with(std::cell::Cell::get), 1);
    assert_eq!(fam_direct.places.get(), 0);
    let got_direct = dst_direct
        .snapshot_for(&saved_key, &0u8)
        .expect("direct hit");
    assert_eq!(got_direct.data.as_ref(), expected.data.as_ref());

    // Unavailable (`None`): falls back cleanly to chunked `place`.
    SCOPED_ENABLED.with(|f| f.set(false));
    let mut fam_fb = ScopedFamily {
        places: std::cell::Cell::new(0),
    };
    let mut dst_fb = store(1);
    disk.promote(&mut fam_fb, &mut dst_fb, &0u8, &prompt);
    assert!(fam_fb.places.get() > 0);
    let got_fb = dst_fb.snapshot_for(&saved_key, &0u8).expect("fallback hit");
    assert_eq!(got_fb.data.as_ref(), expected.data.as_ref());
}

#[test]
fn nothing_is_written_while_the_host_has_memory_and_a_stop_writes_the_tips() {
    let dir = tempfile::tempdir().unwrap();
    let mut disk = open(dir.path(), 2);
    let mut store = store(2);
    put(&mut store, 1_500, 1, SaveKind::Tip);
    put(&mut store, 1_600, 2, SaveKind::Periodic);
    // At the watermark with memory to spare: no write.
    disk.spill_over_watermark(&Fake, &store, false);
    assert!(!disk.pending());
    assert_eq!(disk.tier.cache.entry_count(), 0);
    // A graceful stop writes the live tip only.
    disk.drain_within(&Fake, &store, &PATIENT);
    assert_eq!(disk.tier.cache.entry_count(), 1);
    assert_eq!(disk.tier.counters.stop.entries, 1);
}

#[test]
fn a_short_host_spills_the_oldest_entries_past_the_watermark() {
    let dir = tempfile::tempdir().unwrap();
    let mut disk = open(dir.path(), 2);
    let mut store = store(2);
    let first = put(&mut store, 1_500, 1, SaveKind::Periodic);
    put(&mut store, 1_600, 2, SaveKind::Periodic);
    disk.spill_over_watermark(&Fake, &store, true);
    pump_until_idle(&mut disk);
    assert_eq!(
        disk.tier.counters.watermark.entries, 1,
        "one entry is pushed out"
    );
    assert!(
        disk.tier.cache.has_exact(&first),
        "the least recently used one"
    );
}

#[test]
fn entries_over_the_byte_bound_go_to_disk_oldest_first() {
    // Sizes oldest first: the bound keeps what fits of the newest, and writes the rest.
    assert_eq!(over_budget_picks(&[10, 10, 10], 30), Vec::<usize>::new());
    assert_eq!(over_budget_picks(&[10, 10, 10], 25), vec![0]);
    assert_eq!(over_budget_picks(&[10, 10, 10], 10), vec![0, 1]);
    assert_eq!(over_budget_picks(&[10, 10, 10], 0), vec![0, 1, 2]);
    assert_eq!(over_budget_picks(&[], 0), Vec::<usize>::new());

    let dir = tempfile::tempdir().unwrap();
    let mut disk = open(dir.path(), 8);
    let mut store = store(8);
    let first = put(&mut store, 1_500, 1, SaveKind::Periodic);
    let second = put(&mut store, 1_600, 2, SaveKind::Periodic);
    let third = put(&mut store, 1_700, 3, SaveKind::Periodic);
    // No bound, and a host with room: the count watermark is far off, nothing is written.
    disk.spill_over_budget(&Fake, &store);
    assert!(!disk.pending());
    // A bound that holds the newest two: the oldest goes.
    disk.host_bytes = Some((Fake::bytes_of(1_600) + Fake::bytes_of(1_700)) as u64);
    disk.spill_over_budget(&Fake, &store);
    pump_until_idle(&mut disk);
    assert!(disk.tier.cache.has_exact(&first));
    assert!(!disk.tier.cache.has_exact(&second));
    assert!(!disk.tier.cache.has_exact(&third));
    // A bound below the only entry: it is written.
    let dir = tempfile::tempdir().unwrap();
    let mut disk = open(dir.path(), 8);
    let mut alone = self::store(8);
    let only = put(&mut alone, 1_700, 3, SaveKind::Periodic);
    disk.host_bytes = Some(10);
    disk.spill_over_budget(&Fake, &alone);
    pump_until_idle(&mut disk);
    assert!(disk.tier.cache.has_exact(&only));
}

#[test]
fn a_restart_restores_what_a_stop_wrote_byte_for_byte() {
    let dir = tempfile::tempdir().unwrap();
    let written = {
        let mut disk = open(dir.path(), 2);
        let mut store = store(2);
        let tip = put(&mut store, 1_500, 3, SaveKind::Tip);
        disk.drain_within(&Fake, &store, &PATIENT);
        (tip, snap(1_500, 3))
    };
    // A new process: an empty store and the same directory.
    let mut disk = open(dir.path(), 2);
    let mut store = store(2);
    let mut prompt = written.0.clone();
    prompt.extend(key(50, 9));
    disk.promote(&mut Fake, &mut store, &0u8, &prompt);
    assert_eq!(disk.tier.counters.restored, 1);
    let restored = store.snapshots().next().expect("the entry is in the store");
    assert_eq!(restored.positions, 1_500);
    assert_eq!(
        *restored.data, *written.1.data,
        "the bytes are the ones saved"
    );
    let tier = restore_tier(Some(&mut disk), written.0.len(), None);
    assert_eq!(tier.source, PrefixSource::Disk);
    assert_eq!(tier.disk_bytes, Fake::bytes_of(1_500) as u64);
    // A prompt the store already covers is not read again.
    disk.promote(&mut Fake, &mut store, &0u8, &prompt);
    assert_eq!(disk.tier.counters.restored, 1);
}

#[test]
fn a_damaged_entry_is_a_miss_that_leaves_the_store_empty() {
    let dir = tempfile::tempdir().unwrap();
    let tip = {
        let mut disk = open(dir.path(), 2);
        let mut store = store(2);
        let tip = put(&mut store, 1_500, 4, SaveKind::Tip);
        disk.drain_within(&Fake, &store, &PATIENT);
        tip
    };
    // Flip a byte in the second object of the stored entry.
    let objects = dir.path().join("cache").join("objects");
    let mut files: Vec<_> = std::fs::read_dir(&objects)
        .unwrap()
        .flatten()
        .map(|item| item.path())
        .collect();
    files.sort();
    let victim = files.last().unwrap();
    let mut bytes = std::fs::read(victim).unwrap();
    let at = bytes.len() / 2;
    bytes[at] ^= 0x40;
    std::fs::write(victim, bytes).unwrap();
    let mut disk = open(dir.path(), 2);
    let mut store = store(2);
    let mut prompt = tip.clone();
    prompt.extend(key(50, 9));
    disk.promote(&mut Fake, &mut store, &0u8, &prompt);
    assert_eq!(disk.tier.counters.restored, 0);
    assert!(store.snapshots().next().is_none());
    assert_eq!(
        disk.tier.cache.entry_count(),
        0,
        "the damaged entry is removed"
    );
}

#[test]
fn a_prompt_the_load_cannot_hold_is_a_logged_miss() {
    let dir = tempfile::tempdir().unwrap();
    let mut disk = open(dir.path(), 2);
    let mut store = store(2);
    let tip = put(&mut store, 4_500, 5, SaveKind::Tip);
    // The family refuses to lay out an entry past its capacity: nothing is queued or written.
    disk.drain_within(&Fake, &store, &PATIENT);
    assert_eq!(disk.tier.cache.entry_count(), 0);
    let mut prompt = tip;
    prompt.extend(key(10, 1));
    let mut other = store_empty();
    disk.promote(&mut Fake, &mut other, &0u8, &prompt);
    assert_eq!(disk.tier.counters.restored, 0);
}

fn store_empty() -> PrefixStore<Snap, u8> {
    store(2)
}

#[test]
fn a_short_snapshot_or_a_key_of_the_wrong_length_is_not_offered() {
    let short = snap(10, 1);
    assert!(
        held_of(
            &Fake,
            &key(11, 1),
            SaveKind::Tip,
            &short,
            Reason::Stop,
            None
        )
        .is_none()
    );
    let long = snap(1_500, 1);
    assert!(
        held_of(
            &Fake,
            &key(1_500, 1),
            SaveKind::Tip,
            &long,
            Reason::Stop,
            None
        )
        .is_none()
    );
    let held = held_of(
        &Fake,
        &key(1_501, 1),
        SaveKind::Tip,
        &long,
        Reason::Stop,
        None,
    )
    .unwrap();
    assert_eq!((held.positions, held.capture), (1_500, Capture::Tip));
    assert_eq!(held.bytes, Fake::bytes_of(1_500) as u64);
}

#[test]
fn the_budget_bounds_what_the_system_has_free() {
    assert_eq!(bounded_by_cap(Some(10), 100, 70), Some(10));
    assert_eq!(bounded_by_cap(Some(50), 100, 70), Some(30));
    assert_eq!(bounded_by_cap(Some(50), 100, 100), Some(0));
    assert_eq!(
        bounded_by_cap(Some(50), 100, 130),
        Some(0),
        "an engine over its cap leaves nothing"
    );
    assert_eq!(bounded_by_cap(None, 100, 70), None);
}

#[test]
fn an_entry_already_on_disk_is_not_prepared_again_by_the_next_save() {
    let dir = tempfile::tempdir().unwrap();
    let mut disk = open(dir.path(), 8);
    let mut held = store(8);
    let only = put(&mut held, 1_700, 3, SaveKind::Periodic);
    disk.host_bytes = Some(10);
    PREPARES.with(|count| count.set(0));
    disk.spill_over_budget(&Fake, &held);
    assert_eq!(
        PREPARES.with(|count| count.get()),
        1,
        "the first save prepares it"
    );
    // While it is queued, a second save asks again and prepares nothing.
    disk.spill_over_budget(&Fake, &held);
    assert_eq!(PREPARES.with(|count| count.get()), 1, "queued");
    // Hold writer commands after the last chunk leaves RAM, before publication.
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    let writer = std::mem::replace(&mut disk.tier.cache.commands, tx);
    disk.pump_with(&Fake, usize::MAX);
    assert_eq!(disk.tier.pending_bytes(), 0);
    assert!(disk.pending());
    assert!(!disk.is_durably_published_in_scope(&only, None));
    disk.spill_over_budget(&Fake, &held);
    disk.pump_with(&Fake, usize::MAX);

    // An implicit scope follows the active namespace, not the last writer.
    disk.set_tenant_scope(Some("other"));
    assert!(!disk.tier.has_scoped(&only, None));
    assert!(!disk.tier.has_scoped(&only, Some("other")));
    disk.set_tenant_scope(None);
    for command in rx.try_iter() {
        writer.send(command).unwrap();
    }
    disk.tier.cache.commands = writer;
    pump_until_idle(&mut disk);
    assert_eq!(disk.tier.counters.saved, 1, "one publication");
    assert!(disk.is_durably_published_in_scope(&only, None));
    assert!(disk.tier.cache.has_exact(&only));
    // Once it is on disk, every later save leaves it alone.
    disk.spill_over_budget(&Fake, &held);
    disk.spill_over_budget(&Fake, &held);
    assert_eq!(PREPARES.with(|count| count.get()), 1, "on disk");
}

#[test]
fn failed_writes_release_the_key_for_retry_during_copy_and_after_handoff() {
    // The hash-first writer buffers a whole object before the first staging write.
    let positions = 1_700;
    let first_object = Fake::bytes_of(positions) / 3;
    for budget in [first_object, usize::MAX] {
        let dir = tempfile::tempdir().unwrap();
        let mut disk = open(dir.path(), 8);
        let mut held = store(8);
        let only = put(&mut held, positions, 3, SaveKind::Periodic);
        disk.host_bytes = Some(10);
        disk.spill_over_budget(&Fake, &held);
        let inject = |disk: &HostStoreDisk, fail| {
            disk.tier
                .cache
                .shared
                .root
                .set_inject_partial_write_failure(fail);
        };
        inject(&disk, true);
        disk.pump_with(&Fake, budget);
        assert_eq!(disk.tier.pending_bytes() == 0, budget == usize::MAX);
        assert!(
            disk.tier
                .cache
                .wait_idle(std::time::Duration::from_secs(30))
        );
        disk.pump_with(&Fake, 0);
        assert_eq!(disk.tier.counters.failed, 1);
        assert!(!disk.pending());
        assert!(!disk.tier.has_scoped(&only, None));

        inject(&disk, false);
        disk.spill_over_budget(&Fake, &held);
        pump_until_idle(&mut disk);
        assert!(disk.is_durably_published_in_scope(&only, None));
    }
}

#[test]
fn byte_bound_spills_leave_the_pinned_roots_for_last_and_say_why() {
    let dir = tempfile::tempdir().unwrap();
    let mut disk = open(dir.path(), 8);
    let mut held: PrefixStore<Snap, u8> = PrefixStore::with_limits(StoreLimits {
        roots: 2,
        entries: 8,
    });
    let root = put(&mut held, 1_600, 1, SaveKind::Root);
    let oldest = put(&mut held, 1_500, 2, SaveKind::Periodic);
    put(&mut held, 1_700, 3, SaveKind::Periodic);
    // One byte under what the store holds: one entry must go, and it is the oldest unpinned one.
    let total: usize = [1_600, 1_500, 1_700].map(Fake::bytes_of).iter().sum();
    disk.host_bytes = Some(total as u64 - 1);
    disk.spill_over_budget(&Fake, &held);
    pump_until_idle(&mut disk);
    assert!(
        disk.tier.cache.has_exact(&oldest),
        "the oldest unpinned entry"
    );
    assert!(!disk.tier.cache.has_exact(&root), "the root stays for last");
    assert_eq!(disk.tier.counters.budget.entries, 1);
    assert_eq!(disk.tier.counters.watermark.entries, 0);
    assert!(
        disk.tier
            .counters
            .summary()
            .contains("over the byte budget"),
        "the log line names the reason"
    );
}

#[test]
fn an_opened_tier_takes_the_bound_the_plan_resolved() {
    for bound in [Some(1_234u64), None] {
        let dir = tempfile::tempdir().unwrap();
        let resolved = Resolved {
            dir: dir.path().join("cache"),
            quota_bytes: 1 << 30,
            host_bytes: bound,
        };
        let disk = crate::family::kv_disk::with_test_probe_rate(
            crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
            || HostStoreDisk::open("fake", &resolved, "test", &load(), 2),
        )
        .unwrap();
        assert_eq!(disk.host_bytes, bound);
    }
}

/// Runs `body` with `host` as the facts the default budget reads, then restores the real ones.
fn with_fake_host<T>(host: crate::family::mem::HostFacts, body: impl FnOnce() -> T) -> T {
    use crate::family::mem::FAKE_HOST;
    FAKE_HOST.with(|fake| *fake.borrow_mut() = Some(host));
    let result = body();
    FAKE_HOST.with(|fake| *fake.borrow_mut() = None);
    result
}

fn fake_host(cgroup_remaining: Option<u64>) -> crate::family::mem::HostFacts {
    crate::family::mem::HostFacts::from_meminfo(
        "test",
        "MemTotal: 67108864 kB\nMemAvailable: 62914560 kB\n",
        cgroup_remaining,
    )
    .unwrap()
}

#[test]
fn the_default_budget_leaves_out_what_the_engine_holds() {
    with_fake_host(fake_host(None), || {
        let none = default_host_budget(0).expect("the machine's memory is known");
        let held = default_host_budget(1 << 30).expect("the machine's memory is known");
        assert_eq!(
            none - held,
            none.min(1 << 30),
            "a host with less room leaves none"
        );
        assert_eq!(default_host_budget(u64::MAX), Some(0), "never below zero");
    });
}

/// A vector-landed family that sets a planner budget, and one that keeps the trait default.
struct Planned(u64);
struct Plain;

macro_rules! test_family {
    ($name:ident) => {
        impl VecFamily for $name {
            type Snapshot = Snap;
            type Path = u8;
            const LABEL: &'static str = "planned";

            fn longest_entry(&self) -> usize {
                4_000
            }
            fn part_bytes(&self, positions: usize) -> Result<Vec<usize>, EngError> {
                Ok(vec![Fake::bytes_of(positions)])
            }
            fn view_of(&self, _snapshot: &Snap) -> Option<SnapshotView> {
                None
            }
            fn finish(&mut self, _landing: Vec<u8>, positions: usize) -> Result<Snap, EngError> {
                Ok(snap(positions, 0))
            }
            fn resident(&self) -> u64 {
                4_096
            }
            test_family!(@budget $name);
        }
    };
    (@budget Planned) => {
        fn budget_bytes(&self) -> Option<u64> {
            Some(self.0)
        }
    };
    (@budget Plain) => {};
}

test_family!(Planned);
test_family!(Plain);

#[test]
fn a_family_budget_reaches_the_tier_through_the_shared_trait() {
    assert_eq!(HostFamily::host_budget(&Planned(77)), Some(77));
    with_fake_host(fake_host(Some(12 << 30)), || {
        assert_eq!(
            HostFamily::host_budget(&Plain),
            default_host_budget(4_096),
            "without a planner budget the trait default: the machine's, less what the family holds"
        );
    });
}

/// A family of vector snapshots that keeps every shared default for host memory, as the
/// vector-landed tiers (Gemma 4 on the card, Qwen3.6 on a Mac) do. Its entries are written and
/// read back through the tier.
#[cfg(not(target_os = "macos"))]
struct Defaulted;

#[cfg(not(target_os = "macos"))]
impl VecFamily for Defaulted {
    type Snapshot = Snap;
    type Path = u8;
    const LABEL: &'static str = "defaulted";

    fn longest_entry(&self) -> usize {
        4_000
    }
    fn part_bytes(&self, positions: usize) -> Result<Vec<usize>, EngError> {
        Ok(vec![Fake::bytes_of(positions)])
    }
    fn view_of(&self, snapshot: &Snap) -> Option<SnapshotView> {
        Some(SnapshotView {
            positions: snapshot.positions,
            bytes: snapshot.data.len() as u64,
            slot: Rc::clone(&snapshot.data) as Rc<dyn SlotBytes>,
        })
    }
    fn finish(&mut self, landing: Vec<u8>, positions: usize) -> Result<Snap, EngError> {
        Ok(Snap {
            positions,
            data: Rc::new(landing),
        })
    }
}

/// The positions of the entries the admission tests write: 3000 KiB each.
const ENTRY: usize = 1_024;

/// `MemAvailable` of a 64 GiB host with room: 60 GiB, in KiB.
#[cfg(not(target_os = "macos"))]
const ROOMY_KIB: u64 = 62_914_560;

/// The facts of a 64 GiB host with `available_kib` of `MemAvailable`, inside a cgroup when
/// `cgroup` names the bytes it has not charged and the reclaimable file cache it holds.
#[cfg(not(target_os = "macos"))]
fn host_of(available_kib: u64, cgroup: Option<(u64, u64)>) -> crate::family::mem::HostFacts {
    let meminfo = format!("MemTotal: 67108864 kB\nMemAvailable: {available_kib} kB\n");
    let host = crate::family::mem::HostFacts::from_meminfo(
        "test",
        &meminfo,
        cgroup.map(|(unused, _)| unused),
    )
    .unwrap();
    match cgroup {
        Some((_, cache)) => host.with_reclaimable_cache(cache),
        None => host,
    }
}

/// The hosts an entry of `bytes` is judged on, each with whether the save rule admits the entry
/// and whether the cgroup-clamped budget, the figure reads took before, did:
/// - a cgroup the model read filled with reclaimable file cache, with a few bytes unused;
/// - the same cgroup with too little cache to fund the entry;
/// - a bare host whose free memory reaches into the OS floor;
/// - a bare host with room.
#[cfg(not(target_os = "macos"))]
fn hosts(bytes: u64) -> [(crate::family::mem::HostFacts, bool, bool); 4] {
    use crate::family::mem::{GIB, HOST_MARGIN_BYTES, os_floor_of};
    let into_floor_kib = (os_floor_of(64 * GIB) + bytes / 2) / 1024;
    [
        (
            host_of(ROOMY_KIB, Some((4_096, HOST_MARGIN_BYTES + bytes))),
            true,
            false,
        ),
        (
            host_of(ROOMY_KIB, Some((4_096, HOST_MARGIN_BYTES + bytes / 2))),
            false,
            false,
        ),
        (host_of(into_floor_kib, None), false, true),
        (host_of(ROOMY_KIB, None), true, true),
    ]
}

/// Writes tips of `ENTRY` positions with the given key seeds to a tier in `dir`, as a graceful
/// stop does, and returns their keys.
#[cfg(not(target_os = "macos"))]
fn written_tips(dir: &std::path::Path, seeds: &[u32]) -> Vec<Vec<u32>> {
    let mut disk = open(dir, seeds.len());
    let mut store = store(seeds.len());
    let tips = seeds
        .iter()
        .map(|&seed| put(&mut store, ENTRY, seed, SaveKind::Tip))
        .collect();
    disk.drain_within(&Defaulted, &store, &PATIENT);
    assert_eq!(
        disk.tier.cache.entry_count(),
        seeds.len(),
        "every tip is on disk"
    );
    tips
}

/// A prompt that `tip` is a stored prefix of.
#[cfg(not(target_os = "macos"))]
fn after(tip: &[u32]) -> Vec<u32> {
    let mut prompt = tip.to_vec();
    prompt.extend(key(50, 9));
    prompt
}

/// A read of an entry lands exactly where a save of it is admitted, whatever the host:
/// - Inside a cgroup, the file cache a model read left behind does not refuse a read that the
///   save rule admits.
/// - A cgroup without that room refuses both.
/// - On a bare host, a read keeps out of the OS floor as a save does.
///
/// The cgroup-clamped budget that reads took before refused the first read and admitted the
/// third.
#[cfg(not(target_os = "macos"))]
#[test]
fn a_read_is_admitted_exactly_where_a_save_of_the_entry_is() {
    let bytes = Fake::bytes_of(ENTRY) as u64;
    for (at, (host, admitted, budget_admitted)) in hosts(bytes).into_iter().enumerate() {
        assert_eq!(
            host.admit_payload(bytes, "a save").is_ok(),
            admitted,
            "host {at}: the save rule"
        );
        assert_eq!(
            host.budget() >= bytes,
            budget_admitted,
            "host {at}: the budget figure"
        );
        let dir = tempfile::tempdir().unwrap();
        let tips = written_tips(dir.path(), &[1]);
        // A new process: an empty store and the same directory.
        let mut disk = open(dir.path(), 1);
        let mut store = store(1);
        with_fake_host(host, || {
            disk.promote(&mut Defaulted, &mut store, &0u8, &after(&tips[0]))
        });
        assert_eq!(
            disk.tier.counters.restored,
            u64::from(admitted),
            "host {at}: the read"
        );
        assert_eq!(
            disk.tier.counters.missed,
            u64::from(!admitted),
            "host {at}: a refused read is a miss"
        );
        assert_eq!(store.snapshots().next().is_some(), admitted, "host {at}");
    }
}

/// Restores that run one after another each read the room the earlier ones left.
///
/// Inside a cgroup with room for one entry, the first read lands. The cgroup is at its limit, so
/// the landing takes its bytes from the reclaimable file cache. The second read no longer fits
/// and is a miss. A host's reads run one at a time on its thread, so this is what two sessions
/// restoring together get.
#[cfg(not(target_os = "macos"))]
#[test]
fn each_restore_is_admitted_against_the_room_the_restores_before_it_left() {
    use crate::family::mem::HOST_MARGIN_BYTES;
    let bytes = Fake::bytes_of(ENTRY) as u64;
    let dir = tempfile::tempdir().unwrap();
    let tips = written_tips(dir.path(), &[1, 2]);
    let mut disk = open(dir.path(), 2);
    let mut store = store(2);
    let cache = HOST_MARGIN_BYTES + bytes + bytes / 2;
    with_fake_host(host_of(ROOMY_KIB, Some((4_096, cache))), || {
        disk.promote(&mut Defaulted, &mut store, &0u8, &after(&tips[0]))
    });
    assert_eq!(disk.tier.counters.restored, 1, "the first read fits");
    with_fake_host(host_of(ROOMY_KIB, Some((4_096, cache - bytes))), || {
        disk.promote(&mut Defaulted, &mut store, &0u8, &after(&tips[1]))
    });
    assert_eq!(disk.tier.counters.restored, 1);
    assert_eq!(disk.tier.counters.missed, 1, "the second read does not fit");
    assert_eq!(store.snapshots().count(), 1, "only the first entry is held");
}

/// The spill check after a save reads the same room as a read and a save do. It finds the host
/// short exactly where the save rule refuses one more entry, before the headroom it adds. This
/// holds both for a family on the trait's own default and for a vector-landed one.
#[cfg(not(target_os = "macos"))]
#[test]
fn the_spill_check_reads_the_room_a_save_is_admitted_against() {
    let bytes = Fake::bytes_of(ENTRY) as u64;
    for (at, (host, admitted, _)) in hosts(bytes).into_iter().enumerate() {
        let room = Some(host.payload_spare());
        with_fake_host(host, || {
            assert_eq!(Fake.host_available(), room, "host {at}: the trait default");
            assert_eq!(
                Defaulted.host_available(),
                room,
                "host {at}: the vector default"
            );
            assert_eq!(
                host_memory_is_short(Fake.host_available(), 0, bytes),
                !admitted,
                "host {at}: short where a save is refused"
            );
        });
    }
}

/// A save at the watermark spills only when the room a save is admitted against is under the
/// start plan's headroom plus one more entry. Inside a cgroup, the room already keeps the host
/// margin back, so the check keeps both. A host with room for the headroom and one more entry
/// writes nothing. With a little less, the entry the next save would push out goes to disk.
#[cfg(not(target_os = "macos"))]
#[test]
fn a_save_at_the_watermark_spills_only_without_the_headroom_and_one_more_entry() {
    use crate::family::mem::{HOST_HEADROOM_BYTES, HOST_MARGIN_BYTES};
    let bytes = Fake::bytes_of(ENTRY) as u64;
    let room_for_one = HOST_MARGIN_BYTES + HOST_HEADROOM_BYTES + bytes;
    for (cache, spilled) in [(room_for_one, 0), (room_for_one - 8_192, 1)] {
        let dir = tempfile::tempdir().unwrap();
        let mut disk = open(dir.path(), 2);
        let mut store = store(2);
        let first = put(&mut store, ENTRY, 1, SaveKind::Periodic);
        put(&mut store, ENTRY, 2, SaveKind::Periodic);
        with_fake_host(host_of(ROOMY_KIB, Some((4_096, cache))), || {
            disk.spill_after_save(&Defaulted, &store)
        });
        let began = Instant::now();
        while disk.pending() {
            disk.pump(&Defaulted);
            assert!(began.elapsed().as_secs() < 240, "the writer stalls");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(disk.tier.counters.watermark.entries, spilled);
        assert_eq!(
            disk.tier.counters.budget.entries, 0,
            "no byte bound is crossed"
        );
        assert_eq!(
            disk.tier.cache.has_exact(&first),
            spilled == 1,
            "the least recently used entry"
        );
    }
}

/// A failed durability drain (copy failure or skipped layout during graceful stop) must record
/// `complete = false` and non-zero `unwritten` with zero persisted entries, never claiming that
/// checkpoints were written to disk.
#[test]
fn failed_durability_drain_does_not_claim_completion_or_persistence() {
    use crate::family::kv_disk::{HostFamily, SlabLayout, SlotBytes, SnapshotView};
    use std::rc::Rc;

    struct FailingSlot;
    impl SlotBytes for FailingSlot {
        fn read(&self, _at: usize, _out: &mut [u8]) -> Result<(), EngError> {
            Err(EngError::Backend {
                operation: "kv_disk_test",
                message: "injected slot read failure during drain".to_owned(),
            })
        }
    }

    struct FailingReadFamily;
    impl HostFamily for FailingReadFamily {
        type Snapshot = Snap;
        type Path = u8;
        type Landing = Vec<u8>;

        fn view(&self, snapshot: &Snap) -> Option<SnapshotView> {
            Some(SnapshotView {
                positions: snapshot.positions,
                bytes: snapshot.data.len() as u64,
                slot: Rc::new(FailingSlot),
            })
        }
        fn layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
            Fake.layout(positions)
        }
        fn begin_landing(
            &mut self,
            tier: &mut DiskTier,
            positions: usize,
            layout: &SlabLayout,
        ) -> Result<Vec<u8>, EngError> {
            Fake.begin_landing(tier, positions, layout)
        }
        fn place(&self, landing: &mut Vec<u8>, slab: usize, part: &[u8]) -> Result<(), EngError> {
            Fake.place(landing, slab, part)
        }
        fn finish_landing(&mut self, landing: Vec<u8>, positions: usize) -> Result<Snap, EngError> {
            Fake.finish_landing(landing, positions)
        }
    }

    struct FailingLayoutFamily;
    impl HostFamily for FailingLayoutFamily {
        type Snapshot = Snap;
        type Path = u8;
        type Landing = Vec<u8>;

        fn view(&self, snapshot: &Snap) -> Option<SnapshotView> {
            Fake.view(snapshot)
        }
        fn layout(&self, _positions: usize) -> Result<SlabLayout, EngError> {
            Err(EngError::BadRequest("injected layout refusal".to_owned()))
        }
        fn begin_landing(
            &mut self,
            tier: &mut DiskTier,
            positions: usize,
            layout: &SlabLayout,
        ) -> Result<Vec<u8>, EngError> {
            Fake.begin_landing(tier, positions, layout)
        }
        fn place(&self, landing: &mut Vec<u8>, slab: usize, part: &[u8]) -> Result<(), EngError> {
            Fake.place(landing, slab, part)
        }
        fn finish_landing(&mut self, landing: Vec<u8>, positions: usize) -> Result<Snap, EngError> {
            Fake.finish_landing(landing, positions)
        }
    }

    // 1. Copy/write failure during drain must mark drain incomplete and report unwritten + failed.
    let dir1 = tempfile::tempdir().unwrap();
    let mut disk1 = open(dir1.path(), 2);
    let mut store1 = store(2);
    put(&mut store1, ENTRY, 11, SaveKind::Tip);
    disk1.drain_within(&FailingReadFamily, &store1, &PATIENT);
    let out1 = disk1.last_drain_outcome().expect("drain outcome recorded");
    assert!(
        !out1.complete,
        "failed drain must not report complete=true: {out1:?}"
    );
    assert_eq!(
        out1.persisted_entries, 0,
        "no entries persisted on failure: {out1:?}"
    );
    assert_eq!(
        out1.disk_entries, 0,
        "disk cache must stay empty on failure: {out1:?}"
    );
    assert_eq!(
        out1.unwritten, 1,
        "failed tip must be counted as unwritten: {out1:?}"
    );
    assert_eq!(
        out1.failed, 1,
        "failed counter must record the error: {out1:?}"
    );

    // 2. Skipped layout during drain must likewise mark drain incomplete and unwritten.
    let dir2 = tempfile::tempdir().unwrap();
    let mut disk2 = open(dir2.path(), 2);
    let mut store2 = store(2);
    put(&mut store2, ENTRY, 12, SaveKind::Tip);
    disk2.drain_within(&FailingLayoutFamily, &store2, &PATIENT);
    let out2 = disk2.last_drain_outcome().expect("drain outcome recorded");
    assert!(
        !out2.complete,
        "skipped drain must not report complete=true: {out2:?}"
    );
    assert_eq!(out2.persisted_entries, 0, "{out2:?}");
    assert_eq!(out2.disk_entries, 0, "{out2:?}");
    assert_eq!(
        out2.unwritten, 1,
        "skipped tip must be counted as unwritten: {out2:?}"
    );

    // 3. Control: healthy drain records complete=true, unwritten=0, persisted_entries=1.
    let dir3 = tempfile::tempdir().unwrap();
    let mut disk3 = open(dir3.path(), 2);
    let mut store3 = store(2);
    put(&mut store3, ENTRY, 13, SaveKind::Tip);
    disk3.drain_within(&Fake, &store3, &PATIENT);
    let out3 = disk3.last_drain_outcome().expect("drain outcome recorded");
    assert!(out3.complete, "healthy drain must complete: {out3:?}");
    assert_eq!(out3.persisted_entries, 1, "{out3:?}");
    assert_eq!(out3.disk_entries, 1, "{out3:?}");
    assert_eq!(out3.unwritten, 0, "{out3:?}");
    assert_eq!(out3.failed, 0, "{out3:?}");
}

#[test]
fn legacy_entries_migrate_losslessly_and_preserve_canonical_priority_and_fail_closed() {
    use crate::family::kv_disk::{HEALTHY_TEST_PROBE_RATE_BPS, with_test_probe_rate};
    use std::sync::{Arc, atomic::AtomicBool};

    fn canonical_load(weights: &str) -> LoadIdentity {
        let mut id = load();
        id.weights = weights.into();
        id.layout = "step-state-v2".into();
        id.family.snapshot_schema = "step.state-snapshot.v2";
        id.family.payload_abi = "test.payload.v2";
        id
    }

    fn legacy_load(weights: &str) -> LoadIdentity {
        let mut id = load();
        id.weights = weights.into();
        id
    }

    fn permute_v1_to_v2(v1: &[u8]) -> Vec<u8> {
        let third = v1.len() / 3;
        let mut out = Vec::with_capacity(v1.len());
        out.extend_from_slice(&v1[2 * third..]);
        out.extend_from_slice(&v1[..third]);
        out.extend_from_slice(&v1[third..2 * third]);
        out
    }

    struct MigratingV2Family;

    impl HostFamily for MigratingV2Family {
        type Snapshot = Snap;
        type Path = u8;
        type Landing = Vec<u8>;

        fn view(&self, snapshot: &Snap) -> Option<SnapshotView> {
            Fake.view(snapshot)
        }
        fn layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
            let total = Fake::bytes_of(positions);
            let half = total / 2;
            Ok(SlabLayout {
                objects: vec![
                    vec![Run {
                        slab: 0,
                        bytes: half,
                    }],
                    vec![Run {
                        slab: half,
                        bytes: total - half,
                    }],
                ],
                roles: vec![
                    ObjectRole::FixedState { kind: "deltanet" },
                    ObjectRole::Pages,
                ],
            })
        }
        fn legacy_layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
            Fake.layout(positions)
        }
        fn begin_landing(
            &mut self,
            tier: &mut DiskTier,
            positions: usize,
            layout: &SlabLayout,
        ) -> Result<Vec<u8>, EngError> {
            Fake.begin_landing(tier, positions, layout)
        }
        fn place(&self, landing: &mut Vec<u8>, slab: usize, part: &[u8]) -> Result<(), EngError> {
            Fake.place(landing, slab, part)
        }
        fn finish_landing(&mut self, landing: Vec<u8>, positions: usize) -> Result<Snap, EngError> {
            Fake.finish_landing(landing, positions)
        }
        fn finish_legacy_landing(
            &mut self,
            landing: Vec<u8>,
            positions: usize,
        ) -> Result<Snap, EngError> {
            Ok(Snap {
                positions,
                data: Rc::new(permute_v1_to_v2(&landing)),
            })
        }
    }

    let open_with = |dir: &std::path::Path, id: &LoadIdentity, legacy: Option<&LoadIdentity>| {
        let resolved = Resolved {
            dir: dir.join("cache"),
            quota_bytes: 1 << 30,
            host_bytes: None,
        };
        with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
            HostStoreDisk::open_with_legacy("fake", &resolved, "test", id, legacy, 4)
        })
        .expect("tier opens")
    };

    // 1. Write a legacy v1 entry and drain to disk.
    let dir = tempfile::tempdir().unwrap();
    let v1_id = legacy_load("w-same");
    let v2_id = canonical_load("w-same");
    let entry_len = MIN_POSITIONS + 16;
    let prompt_key = key(entry_len, 41);
    let mut prompt = prompt_key.clone();
    prompt.push(999);
    let original_v1 = snap(entry_len - 1, 17);
    let expected_v2 = permute_v1_to_v2(&original_v1.data);
    {
        let mut disk = open_with(dir.path(), &v1_id, None);
        let mut st = store(4);
        assert!(
            st.save_loaded(
                &prompt_key,
                *prompt_key.last().unwrap(),
                0,
                SaveKind::Tip,
                original_v1.clone(),
            )
            .unwrap()
        );
        disk.drain_within(&Fake, &st, &PATIENT);
        assert_eq!(disk.tier.cache.entry_count(), 1);
    }

    // 2. Reopen as canonical v2 with legacy migration enabled -> sync promote migrates losslessly,
    //    `has_exact` stays false (not yet persisted as v2), and drain persists native v2.
    {
        let mut disk = open_with(dir.path(), &v2_id, Some(&v1_id));
        let cand = disk
            .tier
            .cache
            .lookup(&prompt)
            .expect("legacy candidate found");
        assert!(
            cand.legacy,
            "first lookup must identify legacy v1 candidate"
        );
        assert!(!disk.tier.cache.has_exact(&prompt_key));

        let mut st = store(4);
        let mut fam = MigratingV2Family;
        disk.promote(&mut fam, &mut st, &0, &prompt);
        let restored = st
            .snapshots()
            .next()
            .expect("migrated snapshot restored into host store");
        assert_eq!(restored.data.as_slice(), expected_v2.as_slice());

        // Graceful drain writes the migrated entry under the canonical v2 namespace.
        disk.drain_within(&fam, &st, &PATIENT);
        assert_eq!(
            disk.tier.cache.entry_count(),
            1,
            "canonical namespace must now hold the migrated entry"
        );
        assert!(disk.tier.cache.has_exact(&prompt_key));
    }

    // 3. Reopen as canonical v2 with legacy still configured -> canonical wins on tie (`legacy=false`).
    {
        let disk = open_with(dir.path(), &v2_id, Some(&v1_id));
        let cand = disk
            .tier
            .cache
            .lookup(&prompt)
            .expect("canonical candidate");
        assert!(
            !cand.legacy,
            "canonical v2 entry must take priority over legacy v1 at equal length"
        );
    }

    // 4. Reopen as canonical v2 WITHOUT legacy -> restores directly from persisted v2.
    {
        let mut disk = open_with(dir.path(), &v2_id, None);
        let mut st = store(4);
        let mut fam = MigratingV2Family;
        disk.promote(&mut fam, &mut st, &0, &prompt);
        let restored = st
            .snapshots()
            .next()
            .expect("native v2 entry restores without legacy fallback");
        assert_eq!(restored.data.as_slice(), expected_v2.as_slice());
    }

    // 5. Foreign weights legacy load never matches (strictly fail-closed).
    {
        let foreign_v2 = canonical_load("w-other");
        let foreign_v1 = legacy_load("w-other");
        let disk = open_with(dir.path(), &foreign_v2, Some(&foreign_v1));
        assert!(
            disk.tier.cache.lookup(&prompt).is_none(),
            "different-weights load must never match another model's legacy entries"
        );
    }

    // 6. Async promotion also migrates a legacy v1 entry losslessly.
    let dir_async = tempfile::tempdir().unwrap();
    {
        let mut disk = open_with(dir_async.path(), &v1_id, None);
        let mut st = store(4);
        assert!(
            st.save_loaded(
                &prompt_key,
                *prompt_key.last().unwrap(),
                0,
                SaveKind::Tip,
                original_v1.clone(),
            )
            .unwrap()
        );
        disk.drain_within(&Fake, &st, &PATIENT);
    }
    {
        let mut disk = open_with(dir_async.path(), &v2_id, Some(&v1_id));
        let mut st = store(4);
        let mut fam = MigratingV2Family;
        let cancel = Arc::new(AtomicBool::new(false));
        let started = disk.begin_async_promote(&fam, &st, &0, &prompt, cancel);
        assert!(
            matches!(started, AsyncPromoteStart::Started(_)),
            "expected async migration to start, got {started:?}"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let mut ok = false;
        while std::time::Instant::now() < deadline {
            let done = disk.poll_async_promotes(&mut fam, &mut st, &0);
            if let Some((_, promoted)) = done.first() {
                ok = *promoted;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(ok, "async legacy migration must succeed");
        let restored = st
            .snapshots()
            .next()
            .expect("async migrated snapshot present");
        assert_eq!(restored.data.as_slice(), expected_v2.as_slice());
    }

    // 7. Corrupt legacy object fails closed and removes the damaged legacy entry.
    let dir_corrupt = tempfile::tempdir().unwrap();
    {
        let mut disk = open_with(dir_corrupt.path(), &v1_id, None);
        let mut st = store(4);
        assert!(
            st.save_loaded(
                &prompt_key,
                *prompt_key.last().unwrap(),
                0,
                SaveKind::Tip,
                original_v1,
            )
            .unwrap()
        );
        disk.drain_within(&Fake, &st, &PATIENT);
    }
    let obj_dir = dir_corrupt.path().join("cache").join("objects");
    let first_obj = std::fs::read_dir(&obj_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.is_file())
        .expect("at least one object file");
    let mut raw = std::fs::read(&first_obj).unwrap();
    let mid = raw.len() / 2;
    raw[mid] ^= 0xFF;
    std::fs::write(&first_obj, &raw).unwrap();
    {
        let mut disk = open_with(dir_corrupt.path(), &v2_id, Some(&v1_id));
        let mut st = store(4);
        let mut fam = MigratingV2Family;
        disk.promote(&mut fam, &mut st, &0, &prompt);
        assert!(
            st.snapshots().next().is_none(),
            "corrupted legacy entry must never restore"
        );
        assert!(
            disk.tier.cache.lookup(&prompt).is_none(),
            "corrupted legacy entry must be removed from index"
        );
    }
}

#[test]
fn unscoped_load_identity_derives_isolated_tenant_scopes_through_bind_helper() {
    use crate::family::step::state_disk::bind_step_tenant_scope;

    let dir = tempfile::tempdir().unwrap();
    let mut disk = open(dir.path(), 4);
    let mut st = store(4);
    let prompt_key = key(MIN_POSITIONS + 8, 71);
    let mut prompt = prompt_key.clone();
    prompt.push(9_999);
    let alpha_snap = snap(prompt_key.len() - 1, 11);
    let beta_snap = snap(prompt_key.len() - 1, 22);
    let unscoped_snap = snap(prompt_key.len() - 1, 33);

    bind_step_tenant_scope(&mut st, Some(&mut disk), None, Some("tenant:alpha"));
    assert!(
        st.save_loaded(
            &prompt_key,
            *prompt_key.last().unwrap(),
            0,
            SaveKind::Tip,
            alpha_snap.clone(),
        )
        .unwrap()
    );
    disk.drain_within(&Fake, &st, &PATIENT);

    bind_step_tenant_scope(&mut st, Some(&mut disk), None, Some("tenant:beta"));
    assert!(st.snapshot_for(&prompt_key, &0).is_none());
    assert!(disk.tier.cache.lookup(&prompt).is_none());
    assert!(
        st.save_loaded(
            &prompt_key,
            *prompt_key.last().unwrap(),
            0,
            SaveKind::Tip,
            beta_snap.clone(),
        )
        .unwrap()
    );
    disk.drain_within(&Fake, &st, &PATIENT);

    bind_step_tenant_scope(&mut st, Some(&mut disk), None, None);
    assert!(st.snapshot_for(&prompt_key, &0).is_none());
    assert!(disk.tier.cache.lookup(&prompt).is_none());
    assert!(
        st.save_loaded(
            &prompt_key,
            *prompt_key.last().unwrap(),
            0,
            SaveKind::Tip,
            unscoped_snap.clone(),
        )
        .unwrap()
    );
    disk.drain_within(&Fake, &st, &PATIENT);

    let mut fresh_st = store(4);
    bind_step_tenant_scope(&mut fresh_st, Some(&mut disk), None, Some("tenant:alpha"));
    disk.promote(&mut Fake, &mut fresh_st, &0, &prompt);
    assert_eq!(
        fresh_st
            .snapshot_for(&prompt_key, &0)
            .expect("alpha restored")
            .data
            .as_slice(),
        alpha_snap.data.as_slice()
    );
    bind_step_tenant_scope(&mut fresh_st, Some(&mut disk), None, Some("tenant:beta"));
    assert!(fresh_st.snapshot_for(&prompt_key, &0).is_none());
    disk.promote(&mut Fake, &mut fresh_st, &0, &prompt);
    assert_eq!(
        fresh_st
            .snapshot_for(&prompt_key, &0)
            .expect("beta restored")
            .data
            .as_slice(),
        beta_snap.data.as_slice()
    );
    bind_step_tenant_scope(&mut fresh_st, Some(&mut disk), None, None);
    disk.promote(&mut Fake, &mut fresh_st, &0, &prompt);
    assert_eq!(
        fresh_st
            .snapshot_for(&prompt_key, &0)
            .expect("unscoped restored")
            .data
            .as_slice(),
        unscoped_snap.data.as_slice()
    );
}

#[test]
fn async_promote_and_retry_preserve_job_tenant_scope_across_tenant_switch() {
    use crate::family::kv_disk::{HEALTHY_TEST_PROBE_RATE_BPS, with_test_probe_rate};
    use crate::family::step::state_disk::bind_step_tenant_scope;
    use std::collections::HashSet;
    use std::sync::{Arc, atomic::AtomicBool};

    let dir = tempfile::tempdir().unwrap();
    let resolved = Resolved {
        dir: dir.path().join("cache"),
        quota_bytes: 1 << 30,
        host_bytes: None,
    };
    let mut disk = with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        HostStoreDisk::open("fake", &resolved, "test", &load(), 8)
    })
    .expect("tier opens");

    let long_key = key(MIN_POSITIONS + 24, 53);
    let short_key = long_key[..MIN_POSITIONS + 4].to_vec();
    let mut prompt = long_key.clone();
    prompt.push(7_777);
    let alpha_short_snap = snap(short_key.len() - 1, 13);
    let alpha_long_snap = snap(long_key.len() - 1, 29);
    let beta_long_snap = snap(long_key.len() - 1, 97);
    let unscoped_short_snap = snap(short_key.len() - 1, 41);

    let obj_dir = resolved.dir.join("objects");
    let current_objs = || -> HashSet<std::path::PathBuf> {
        std::fs::read_dir(&obj_dir)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file())
            .collect()
    };

    // 1. Persist Alpha short + long (tracking Alpha's long object files), Beta long, and unscoped short.
    let mut seed_st = store(8);
    bind_step_tenant_scope(&mut seed_st, Some(&mut disk), None, Some("tenant:alpha"));
    assert!(
        seed_st
            .save_loaded(
                &short_key,
                *short_key.last().unwrap(),
                0,
                SaveKind::Tip,
                alpha_short_snap.clone(),
            )
            .unwrap()
    );
    disk.drain_within(&Fake, &seed_st, &PATIENT);
    let before_alpha_long = current_objs();
    let mut seed_alpha_long = store(8);
    bind_step_tenant_scope(
        &mut seed_alpha_long,
        Some(&mut disk),
        None,
        Some("tenant:alpha"),
    );
    assert!(
        seed_alpha_long
            .save_loaded(
                &long_key,
                *long_key.last().unwrap(),
                0,
                SaveKind::Tip,
                alpha_long_snap.clone(),
            )
            .unwrap()
    );
    disk.drain_within(&Fake, &seed_alpha_long, &PATIENT);
    let alpha_long_objs: Vec<std::path::PathBuf> = current_objs()
        .difference(&before_alpha_long)
        .cloned()
        .collect();
    assert!(!alpha_long_objs.is_empty());

    bind_step_tenant_scope(&mut seed_st, Some(&mut disk), None, Some("tenant:beta"));
    assert!(
        seed_st
            .save_loaded(
                &long_key,
                *long_key.last().unwrap(),
                0,
                SaveKind::Tip,
                beta_long_snap.clone(),
            )
            .unwrap()
    );
    disk.drain_within(&Fake, &seed_st, &PATIENT);

    bind_step_tenant_scope(&mut seed_st, Some(&mut disk), None, None);
    assert!(
        seed_st
            .save_loaded(
                &short_key,
                *short_key.last().unwrap(),
                0,
                SaveKind::Tip,
                unscoped_short_snap.clone(),
            )
            .unwrap()
    );
    disk.drain_within(&Fake, &seed_st, &PATIENT);

    let poll_job = |disk: &mut HostStoreDisk, st: &mut PrefixStore<Snap, u8>, job_id: u64| {
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        while Instant::now() < deadline {
            let done = disk.poll_async_promotes(&mut Fake, st, &0);
            if let Some((_, ok)) = done.into_iter().find(|(id, _)| *id == job_id) {
                return ok;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("async promote {job_id} stalled");
    };

    // 2. Start Alpha async promote, switch immediately to Beta before polling, verify isolation.
    let mut live_st = store(8);
    bind_step_tenant_scope(&mut live_st, Some(&mut disk), None, Some("tenant:alpha"));
    let job_alpha = match disk.begin_async_promote(
        &Fake,
        &live_st,
        &0,
        &prompt,
        Arc::new(AtomicBool::new(false)),
    ) {
        AsyncPromoteStart::Started(id) => id,
        _ => panic!("alpha async promote must start"),
    };
    bind_step_tenant_scope(&mut live_st, Some(&mut disk), None, Some("tenant:beta"));
    assert!(poll_job(&mut disk, &mut live_st, job_alpha));
    assert_eq!(live_st.tenant_scope(), Some("tenant:beta"));
    assert!(live_st.snapshot_for(&long_key, &0).is_none());
    bind_step_tenant_scope(&mut live_st, Some(&mut disk), None, Some("tenant:alpha"));
    assert_eq!(
        live_st
            .snapshot_for(&long_key, &0)
            .expect("alpha async promote landed in alpha scope")
            .data
            .as_slice(),
        alpha_long_snap.data.as_slice()
    );

    // 3. Start unscoped (None) async promote, switch immediately to Alpha, verify unscoped isolation.
    bind_step_tenant_scope(&mut live_st, Some(&mut disk), None, None);
    let job_unscoped = match disk.begin_async_promote(
        &Fake,
        &live_st,
        &0,
        &prompt,
        Arc::new(AtomicBool::new(false)),
    ) {
        AsyncPromoteStart::Started(id) => id,
        _ => panic!("unscoped async promote must start"),
    };
    bind_step_tenant_scope(&mut live_st, Some(&mut disk), None, Some("tenant:alpha"));
    assert!(poll_job(&mut disk, &mut live_st, job_unscoped));
    assert_eq!(live_st.tenant_scope(), Some("tenant:alpha"));
    assert!(live_st.snapshot_for(&short_key, &0).is_none());
    bind_step_tenant_scope(&mut live_st, Some(&mut disk), None, None);
    assert_eq!(
        live_st
            .snapshot_for(&short_key, &0)
            .expect("unscoped job landed in unscoped namespace")
            .data
            .as_slice(),
        unscoped_short_snap.data.as_slice()
    );

    // 4. Corrupt Alpha's long object on disk, start Alpha promote (picks corrupt long_key), switch
    //    immediately to Beta, poll until fallback retry completes -> retry MUST pick Alpha's
    //    short_key (never Beta's long_key) and save into Alpha's namespace.
    let mut raw = std::fs::read(&alpha_long_objs[0]).unwrap();
    let mid = raw.len() / 2;
    raw[mid] ^= 0xFF;
    std::fs::write(&alpha_long_objs[0], &raw).unwrap();

    let mut retry_st = store(8);
    bind_step_tenant_scope(&mut retry_st, Some(&mut disk), None, Some("tenant:alpha"));
    let job_retry = match disk.begin_async_promote(
        &Fake,
        &retry_st,
        &0,
        &prompt,
        Arc::new(AtomicBool::new(false)),
    ) {
        AsyncPromoteStart::Started(id) => id,
        _ => panic!("alpha fallback async promote must start"),
    };
    bind_step_tenant_scope(&mut retry_st, Some(&mut disk), None, Some("tenant:beta"));
    assert!(poll_job(&mut disk, &mut retry_st, job_retry));
    assert_eq!(retry_st.tenant_scope(), Some("tenant:beta"));
    assert!(retry_st.snapshot_for(&long_key, &0).is_none());
    assert!(retry_st.snapshot_for(&short_key, &0).is_none());
    bind_step_tenant_scope(&mut retry_st, Some(&mut disk), None, Some("tenant:alpha"));
    assert!(retry_st.snapshot_for(&long_key, &0).is_none());
    assert_eq!(
        retry_st
            .snapshot_for(&short_key, &0)
            .expect("corrupt-fallback retry stayed scoped to alpha")
            .data
            .as_slice(),
        alpha_short_snap.data.as_slice()
    );
}

#[test]
fn vec_landing_handles_zero_zeroed_pages_and_budget_refusal() {
    let empty = object_per_part(&[]);
    assert!(vec_landing("test", &empty, Some(0)).unwrap().is_empty());

    let layout = object_per_part(&[256 * 1024]);
    let buf = vec_landing("test", &layout, Some(256 * 1024)).unwrap();
    assert_eq!(buf.len(), 256 * 1024);
    assert!(buf.iter().all(|&b| b == 0));

    let err = vec_landing("test", &layout, Some(256 * 1024 - 1)).unwrap_err();
    assert!(matches!(err, EngError::MemoryPlan(_)), "{err:?}");
}

#[test]
fn vec_family_default_slab_layout_stripes_large_pages_prefix_stably() {
    struct StripedVec(usize);
    impl VecFamily for StripedVec {
        type Snapshot = Snap;
        type Path = u8;
        const LABEL: &'static str = "striped-vec";
        fn longest_entry(&self) -> usize {
            4_000
        }
        fn part_bytes(&self, _positions: usize) -> Result<Vec<usize>, EngError> {
            Ok(vec![self.0])
        }
        fn view_of(&self, _snapshot: &Snap) -> Option<SnapshotView> {
            None
        }
        fn finish(&mut self, landing: Vec<u8>, positions: usize) -> Result<Snap, EngError> {
            Ok(Snap {
                positions,
                data: Rc::new(landing),
            })
        }
    }
    let stripe = crate::family::kv_disk::slab::FIXED_STATE_STRIPE_BYTES;
    let small = StripedVec(stripe).slab_layout(1_024).unwrap();
    assert_eq!(small.object_bytes(), vec![stripe as u64]);

    let large = StripedVec(stripe * 2 + (4 << 20))
        .slab_layout(1_024)
        .unwrap();
    assert_eq!(
        large.object_bytes(),
        vec![stripe as u64, stripe as u64, 4 << 20]
    );
    assert!(large.roles.iter().all(|role| *role == ObjectRole::Pages));
}
