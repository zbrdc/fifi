//! The shared step's use of the on-disk prefix tier. A saved prefix of the card step is a host
//! [`StateSnapshot`]: the delta-rule ring and record, then the first positions of every attention
//! visit's key and value planes, back to back in one buffer. The family tells the shared
//! host-store adapter ([`HostFamily`]) how an entry is cut into objects (one per part of the
//! buffer: the ring and the record are fixed state, each plane is pages), lets the writer read a
//! stored snapshot's buffer in place, and lands a verified read in one allocation that becomes the
//! new snapshot's buffer. When to write, how long a stop may wait and how a damaged entry falls
//! back are the tier's.

use std::{marker::PhantomData, rc::Rc};

use super::state::{PartKind, SnapshotShape, StateSnapshot};
use crate::{
    EngError,
    family::{
        kv_disk::{
            DiskTier, FamilyContract, HostFamily, LoadIdentity, ObjectRole, Plan, Resolved, Run,
            SlabLayout, SlotBytes, SnapshotView, place_in_vec, vec_landing,
        },
        session::PrefixIdentity,
    },
};

/// What the shared tier calls the card step in its log lines.
pub(crate) const TIER_LABEL: &str = "card step";

/// Names the layout of a snapshot's buffer: bump it when [`StateSnapshot`] stores its parts
/// differently.
const LAYOUT_TAG: &str = "card-step-state-v1";

/// What a single-card load of the shared step fixes about the entries it writes.
const CONTRACT: FamilyContract = FamilyContract {
    adapter: "step.card",
    backend: "cuda.single-card",
    snapshot_schema: "step.state-snapshot.v1",
    payload_abi: "delta-ring-record.kv-planes-by-visit.v1",
    position_policy: "absolute-rope-from-zero",
    render_mode: "chat",
};

/// The card step as the host-store adapter sees it: the shape of its snapshots and the most
/// positions a session of the load can reach (not what the part in the step holds now). `P` is
/// the path its prefix store keeps entries under.
pub(crate) struct StateFamily<'a, P> {
    shape: &'a SnapshotShape,
    longest: usize,
    /// The host memory one more stored entry may take, read when a read begins and after a save:
    /// the figure a save of an entry is admitted against, so a read lands exactly the entries the
    /// store would keep, and the store goes to disk when a save would be refused.
    available: fn(&'static str) -> Option<u64>,
    path: PhantomData<fn() -> P>,
}

impl<'a, P> StateFamily<'a, P> {
    pub(crate) fn new(shape: &'a SnapshotShape, longest: usize) -> Self {
        Self {
            shape,
            longest,
            available: crate::family::mem::entry_room_bytes,
            path: PhantomData,
        }
    }

    /// The family on a host whose free memory `available` reports.
    #[cfg(test)]
    fn with_available(mut self, available: fn(&'static str) -> Option<u64>) -> Self {
        self.available = available;
        self
    }
}

impl<P: PartialEq + Clone> HostFamily for StateFamily<'_, P> {
    type Snapshot = StateSnapshot;
    type Path = P;
    type Landing = Vec<u8>;

    /// A stored snapshot offers its buffer: the writer copies it out while the store still holds
    /// it, so a spill makes no packed copy. A snapshot laid out otherwise is not this load's.
    fn view(&self, snapshot: &StateSnapshot) -> Option<SnapshotView> {
        (snapshot.shape() == self.shape).then(|| SnapshotView {
            positions: snapshot.fed(),
            bytes: snapshot.payload_bytes(),
            slot: snapshot.hold() as Rc<dyn SlotBytes>,
        })
    }

    fn host_available(&self) -> Option<u64> {
        (self.available)(TIER_LABEL)
    }

    fn layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        if positions > self.longest {
            return Err(EngError::ContextLimit(format!(
                "a kv disk entry of {positions} positions is longer than the {} this load can hold",
                self.longest
            )));
        }
        entry_layout(self.shape, positions)
    }

    /// One allocation of the entry's bytes, admitted as a save of the same entry is: against the
    /// host memory one more entry may take now, which the store, the queued writes and every other
    /// owner already hold out of. The read takes nothing more than this until it is stored.
    fn begin_landing(
        &mut self,
        _tier: &mut DiskTier,
        _positions: usize,
        layout: &SlabLayout,
    ) -> Result<Vec<u8>, EngError> {
        vec_landing(TIER_LABEL, layout, self.host_available())
    }

    fn place(&self, landing: &mut Vec<u8>, slab: usize, part: &[u8]) -> Result<(), EngError> {
        place_in_vec(landing, slab, part)
    }

    /// The landing becomes the snapshot's buffer: no copy.
    fn finish_landing(
        &mut self,
        landing: Vec<u8>,
        positions: usize,
    ) -> Result<StateSnapshot, EngError> {
        StateSnapshot::from_parts(self.shape.clone(), positions, landing)
    }
}

/// The layout of an entry of `positions`: one object per part of the snapshot's buffer, back to
/// back in its order. The ring and the record are fixed state (the same size at any length), the
/// planes are pages. A part of no bytes has no object.
pub(crate) fn entry_layout(
    shape: &SnapshotShape,
    positions: usize,
) -> Result<SlabLayout, EngError> {
    let mut at = 0usize;
    let mut layout = SlabLayout {
        objects: Vec::new(),
        roles: Vec::new(),
    };
    for part in shape.parts(positions)? {
        let slab = at;
        at = at
            .checked_add(part.bytes)
            .ok_or_else(|| EngError::MemoryPlan("a kv disk entry's size overflows".into()))?;
        if part.bytes == 0 {
            continue;
        }
        layout.objects.push(vec![Run {
            slab,
            bytes: part.bytes,
        }]);
        layout.roles.push(match part.kind {
            PartKind::Ring => ObjectRole::FixedState {
                kind: shape.ring_role_kind(),
            },
            PartKind::Record => ObjectRole::FixedState {
                kind: shape.record_role_kind(),
            },
            PartKind::Keys | PartKind::Values | PartKind::WindowKeys | PartKind::WindowValues => {
                ObjectRole::Pages
            }
        });
    }
    Ok(layout)
}

/// What names a card-step load to an entry kept outside the process: the checkpoint, the
/// tokenizer and the template it was built under, the layout of a snapshot's buffer, and the
/// numeric path (every choice the load resolved at start that changes the numbers it computes).
pub(crate) fn load_identity(
    identity: &PrefixIdentity,
    shape: &SnapshotShape,
    numeric_path: String,
) -> LoadIdentity {
    LoadIdentity {
        weights: identity.weights.to_string(),
        tokenizer: identity.tokenizer.to_string(),
        template: identity.template.to_string(),
        numeric_path,
        family: CONTRACT,
        layout: format!("{LAYOUT_TAG}; {}", shape.describe()),
    }
}

/// What a pooled card start needs to keep its saved prefixes on disk: the tier's directory and
/// bounds, why it is on, and the checkpoint, tokenizer and template digests its entries are named
/// by. `session_park::open_card_disk` opens the tier from it.
pub(crate) struct DiskPlan {
    pub(crate) resolved: Resolved,
    pub(crate) origin: &'static str,
    pub(crate) identity: PrefixIdentity,
}

impl DiskPlan {
    /// The disk plan of a start whose tier `planned` resolved: none while the tier is off,
    /// otherwise its directory and origin with the digests `identity` names the load's entries by
    /// (asked for only when the tier is on).
    pub(crate) fn of(
        planned: Plan,
        identity: impl FnOnce() -> Result<PrefixIdentity, EngError>,
    ) -> Result<Option<Self>, EngError> {
        let Plan::On { resolved, origin } = planned else {
            return Ok(None);
        };
        Ok(Some(Self {
            resolved,
            origin,
            identity: identity()?,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_disk::HostStoreDisk;
    use crate::family::session::{PrefixStore, SaveKind, StoreLimits};
    use std::{collections::HashSet, path::Path, rc::Weak, time::Duration};

    /// The path the tests' stores keep entries under.
    type Store = PrefixStore<StateSnapshot, u8>;

    /// A small hybrid model: a ring and a record, three attention visits of which the last keeps
    /// no value plane apart, two kv heads of 64 values.
    fn shape(q8_kv: bool) -> SnapshotShape {
        SnapshotShape::for_test(
            Some(4_096),
            Some(8_192),
            vec![true, true, false],
            2,
            64,
            q8_kv,
        )
    }

    /// [`shape`] with other delta-rule buffers or cache form.
    fn shape_with(ring: Option<usize>, record: Option<usize>, q8_kv: bool) -> SnapshotShape {
        SnapshotShape::for_test(ring, record, vec![true, true, false], 2, 64, q8_kv)
    }

    fn snapshot(shape: &SnapshotShape, fed: usize, seed: u8) -> StateSnapshot {
        let data = (0..shape.bytes(fed).unwrap())
            .map(|at| (at as u8).wrapping_mul(31).wrapping_add(seed))
            .collect();
        StateSnapshot::from_parts(shape.clone(), fed, data).unwrap()
    }

    fn key(len: usize, seed: u32) -> Vec<u32> {
        (0..len as u32)
            .map(|at| at.wrapping_mul(7).wrapping_add(seed))
            .collect()
    }

    fn identity() -> PrefixIdentity {
        PrefixIdentity {
            weights: "w".into(),
            tokenizer: "t".into(),
            template: "p".into(),
        }
    }

    const NUMERIC: &str = "card-step kv int8-g32; rope test";

    fn open(dir: &Path, shape: &SnapshotShape, numeric: &str) -> Option<HostStoreDisk> {
        let resolved = Resolved {
            dir: dir.join("cache"),
            quota_bytes: 1 << 30,
            host_bytes: None,
        };
        let load = load_identity(&identity(), shape, numeric.to_owned());
        HostStoreDisk::open(TIER_LABEL, &resolved, "test", &load, 2)
    }

    fn store() -> Store {
        PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 2,
        })
    }

    /// Saves a snapshot of `fed` positions under a key of `fed + 1` tokens.
    fn put(store: &mut Store, shape: &SnapshotShape, fed: usize, seed: u32) -> Vec<u32> {
        let key = key(fed + 1, seed);
        let pending = *key.last().unwrap();
        let saved = store
            .save_loaded(
                &key,
                pending,
                0u8,
                SaveKind::Tip,
                snapshot(shape, fed, seed as u8),
            )
            .unwrap();
        assert!(saved);
        key
    }

    /// A stop that waits as long as the disk needs: the tests run beside others that write a lot.
    const PATIENT: fn(u64, Option<f64>) -> Duration = |_, _| Duration::from_secs(300);

    fn pump_until_idle(disk: &mut HostStoreDisk, family: &StateFamily<'_, u8>) {
        let began = std::time::Instant::now();
        while disk.pending() {
            disk.pump(family);
            assert!(began.elapsed().as_secs() < 240, "the writer stalls");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// The prompt of a later request that shares `prefix` and goes on.
    fn longer(prefix: &[u32]) -> Vec<u32> {
        let mut prompt = prefix.to_vec();
        prompt.extend(key(40, 99));
        prompt
    }

    /// Writes the tip of `fed` positions to a fresh cache in `dir` through a graceful stop.
    fn written(dir: &Path, shape: &SnapshotShape, fed: usize, seed: u32) -> Vec<u32> {
        let family = StateFamily::<u8>::new(shape, 1 << 20);
        let mut disk = open(dir, shape, NUMERIC).expect("the tier opens");
        let mut store = store();
        let key = put(&mut store, shape, fed, seed);
        disk.drain_within(&family, &store, &PATIENT);
        assert_eq!(disk.tier.cache.entry_count(), 1);
        key
    }

    /// The object files of the cache in `dir`, in name order.
    fn object_files(dir: &Path) -> Vec<std::path::PathBuf> {
        let mut files: Vec<_> = std::fs::read_dir(dir.join("cache").join("objects"))
            .unwrap()
            .flatten()
            .map(|item| item.path())
            .collect();
        files.sort();
        files
    }

    #[test]
    fn an_entry_is_one_object_per_part_with_the_fixed_state_first() {
        let fed = 1_500;
        for (q8_kv, plane) in [(false, fed * 2 * 64 * 2), (true, fed * 2 * (64 + 2 * 2))] {
            let plane = plane as u64;
            let shape = shape(q8_kv);
            let layout = entry_layout(&shape, fed).unwrap();
            assert_eq!(
                layout.object_bytes(),
                vec![4_096, 8_192, plane, plane, plane, plane, plane]
            );
            assert_eq!(
                layout.roles[..2],
                [
                    ObjectRole::FixedState {
                        kind: "convolution"
                    },
                    ObjectRole::FixedState { kind: "deltanet" },
                ]
            );
            assert!(
                layout.roles[2..]
                    .iter()
                    .all(|role| *role == ObjectRole::Pages)
            );
            // Back to back, covering the buffer exactly.
            let mut at = 0;
            for run in layout.flat() {
                assert_eq!(run.slab, at);
                at += run.bytes;
            }
            assert_eq!(at, shape.bytes(fed).unwrap());
        }
        // A state without delta-rule buffers has only planes.
        let attention_only = SnapshotShape::for_test(None, None, vec![true], 2, 64, false);
        let layout = entry_layout(&attention_only, 2_000).unwrap();
        assert_eq!(layout.roles, vec![ObjectRole::Pages; 2]);
    }

    #[test]
    fn a_snapshot_buffer_of_the_wrong_length_is_refused() {
        let shape = shape(true);
        let short = vec![0u8; shape.bytes(1_100).unwrap() - 1];
        assert!(StateSnapshot::from_parts(shape.clone(), 1_100, short).is_err());
        let family = StateFamily::<u8>::new(&shape, 1_200);
        assert!(family.layout(1_201).is_err(), "longer than a session holds");
        assert!(family.layout(1_200).is_ok());
    }

    #[test]
    fn a_snapshot_of_another_shape_is_never_offered_or_landed() {
        let shape = shape(true);
        let family = StateFamily::<u8>::new(&shape, 1 << 20);
        let ours = snapshot(&shape, 1_100, 1);
        let view = family.view(&ours).expect("this load's snapshot is offered");
        assert_eq!((view.positions, view.bytes), (1_100, ours.payload_bytes()));
        // The same planes with another cache form, or without the record.
        for other in [
            shape_with(Some(4_096), Some(8_192), false),
            shape_with(Some(4_096), None, true),
        ] {
            assert!(family.view(&snapshot(&other, 1_100, 1)).is_none());
        }
        // A landing of the wrong length never becomes a snapshot.
        let mut family = family;
        let short = vec![0u8; shape.bytes(1_100).unwrap() - 1];
        assert!(family.finish_landing(short, 1_100).is_err());
        let whole = vec![0u8; shape.bytes(1_100).unwrap()];
        let landed = family.finish_landing(whole, 1_100).unwrap();
        assert_eq!((landed.fed(), landed.shape()), (1_100, &shape));
    }

    #[test]
    fn an_entry_of_no_positions_holds_only_the_fixed_state() {
        let shape = shape(true);
        let layout = entry_layout(&shape, 0).unwrap();
        assert_eq!(layout.object_bytes(), vec![4_096, 8_192]);
        assert_eq!(shape.bytes(0).unwrap(), 4_096 + 8_192);
        let attention_only = SnapshotShape::for_test(None, None, vec![true, false], 2, 64, true);
        assert!(entry_layout(&attention_only, 0).unwrap().objects.is_empty());
        assert_eq!(attention_only.bytes(0).unwrap(), 0);
    }

    #[test]
    fn a_restart_restores_the_written_buffer_byte_for_byte_into_its_only_owner() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(true);
        let tip = written(dir.path(), &shape, 1_500, 3);
        // A new process: an empty store and the same directory.
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        let mut store = store();
        let prompt = longer(&tip);
        disk.promote(&mut family, &mut store, &0u8, &prompt);
        assert_eq!(disk.tier.counters.restored, 1);
        let restored = store.snapshots().next().expect("the entry is in the store");
        assert_eq!(restored.fed(), 1_500);
        assert_eq!(restored.shape(), &shape);
        assert_eq!(restored.buffer(), snapshot(&shape, 1_500, 3).buffer());
        // The store holds the only copy: the landing became the snapshot's buffer.
        assert_eq!(std::rc::Rc::strong_count(&restored.hold()), 2);
        // A prompt the store already covers is not read again.
        disk.promote(&mut family, &mut store, &0u8, &prompt);
        assert_eq!(disk.tier.counters.restored, 1);
    }

    #[test]
    fn a_spill_reads_the_stored_buffer_in_place_and_lets_go_once_written() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(false);
        let family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        let mut store = store();
        let first = put(&mut store, &shape, 1_200, 1);
        put(&mut store, &shape, 1_300, 2);
        let oldest = store
            .snapshots()
            .find(|snapshot| snapshot.fed() == 1_200)
            .unwrap()
            .hold();
        assert_eq!(
            std::rc::Rc::strong_count(&oldest),
            2,
            "the store and the test"
        );
        // A short host pushes the oldest entry out: the queued write holds the buffer itself.
        disk.spill_over_watermark(&family, &store, true);
        assert!(disk.pending());
        assert_eq!(std::rc::Rc::strong_count(&oldest), 3, "no packed copy");
        pump_until_idle(&mut disk, &family);
        assert!(disk.tier.cache.has_exact(&first));
        assert_eq!(disk.tier.counters.watermark.entries, 1);
        assert_eq!(std::rc::Rc::strong_count(&oldest), 2, "the write let go");
    }

    #[test]
    fn an_entry_of_another_cache_form_or_numeric_path_is_never_found() {
        let q8 = load_identity(&identity(), &shape(true), NUMERIC.into());
        let f16 = load_identity(&identity(), &shape(false), NUMERIC.into());
        let other_rope = load_identity(&identity(), &shape(true), "card-step rope other".into());
        assert!(q8.is_complete());
        assert_ne!(q8.namespace(), f16.namespace());
        assert_ne!(q8.namespace(), other_rope.namespace());
        // The same load after a restart names the same entries.
        let again = load_identity(&identity(), &shape(true), NUMERIC.into());
        assert_eq!(q8.namespace(), again.namespace());

        // An int8 entry on disk is a miss for an f16 load of the same directory.
        let dir = tempfile::tempdir().unwrap();
        let tip = written(dir.path(), &shape(true), 1_500, 4);
        let f16_shape = shape(false);
        let mut family = StateFamily::<u8>::new(&f16_shape, 1 << 20);
        let mut disk = open(dir.path(), &f16_shape, NUMERIC).expect("the tier opens");
        let mut store = store();
        disk.promote(&mut family, &mut store, &0u8, &longer(&tip));
        assert_eq!(disk.tier.counters.restored, 0);
        assert!(store.snapshots().next().is_none());
    }

    #[test]
    fn a_damaged_entry_is_a_counted_miss_that_is_removed() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(true);
        let tip = written(dir.path(), &shape, 1_500, 5);
        // A flipped byte keeps the object's size: the entry is found at open and fails the
        // verification of its read.
        let victim = object_files(dir.path()).pop().unwrap();
        let mut bytes = std::fs::read(&victim).unwrap();
        let at = bytes.len() / 2;
        bytes[at] ^= 0x40;
        std::fs::write(&victim, bytes).unwrap();
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        assert_eq!(disk.tier.cache.entry_count(), 1, "found at open");
        let mut store = store();
        disk.promote(&mut family, &mut store, &0u8, &longer(&tip));
        assert_eq!(disk.tier.counters.restored, 0);
        assert_eq!(disk.tier.counters.missed, 1);
        assert!(
            store.snapshots().next().is_none(),
            "the prompt is prefilled"
        );
        assert_eq!(disk.tier.cache.entry_count(), 0, "the entry is removed");
    }

    #[test]
    fn a_truncated_entry_is_removed_when_the_tier_opens() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(true);
        let tip = written(dir.path(), &shape, 1_500, 7);
        let victim = object_files(dir.path()).pop().unwrap();
        let bytes = std::fs::read(&victim).unwrap();
        std::fs::write(&victim, &bytes[..bytes.len() / 2]).unwrap();
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        assert_eq!(disk.tier.cache.entry_count(), 0, "removed before any read");
        let mut store = store();
        disk.promote(&mut family, &mut store, &0u8, &longer(&tip));
        assert_eq!(disk.tier.counters.restored, 0);
        assert!(
            store.snapshots().next().is_none(),
            "the prompt is prefilled"
        );
    }

    #[test]
    fn a_directory_that_cannot_be_written_keeps_the_tier_off() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a-file");
        std::fs::write(&file, b"not a directory").unwrap();
        assert!(open(&file, &shape(true), NUMERIC).is_none());
    }

    /// The plan of a tier in `dir` whose entries `identity` names.
    fn plan_in(dir: &Path, identity: PrefixIdentity) -> DiskPlan {
        let resolved = Resolved {
            dir: dir.join("cache"),
            quota_bytes: 1 << 30,
            host_bytes: None,
        };
        let planned = Plan::On {
            resolved,
            origin: "test",
        };
        DiskPlan::of(planned, || Ok(identity))
            .expect("the digests")
            .expect("an on tier has a plan")
    }

    #[test]
    fn a_disk_plan_asks_for_the_digests_only_while_the_tier_is_on() {
        let off = DiskPlan::of(Plan::Off("prefix reuse is off".into()), || {
            panic!("a tier that is off names no entries")
        });
        assert!(matches!(off, Ok(None)));
        let on = plan_in(Path::new("/var/cache/fifi"), identity());
        assert_eq!(on.origin, "test");
        assert_eq!(on.identity, identity());
        let refused = DiskPlan::of(
            Plan::On {
                resolved: on.resolved,
                origin: "test",
            },
            || Err(EngError::Checkpoint("no header digest".into())),
        );
        assert!(matches!(refused, Err(EngError::Checkpoint(_))));
    }

    #[test]
    fn a_host_without_room_for_the_entry_reads_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(true);
        let tip = written(dir.path(), &shape, 1_500, 6);
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20).with_available(|_| Some(4_096));
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        let mut store = store();
        disk.promote(&mut family, &mut store, &0u8, &longer(&tip));
        assert_eq!(disk.tier.counters.restored, 0);
        assert_eq!(disk.tier.counters.missed, 1);
        assert!(store.snapshots().next().is_none());
        assert_eq!(
            disk.tier.cache.entry_count(),
            1,
            "the entry stays for later"
        );
    }

    /// A cgroup the model read filled with page cache leaves a few bytes unused, though most of
    /// its charge is reclaimable. A save of an entry is admitted there, so a read of the same entry
    /// lands; where the save rule refuses the entry, the read does too and the prompt is prefilled.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn a_read_is_admitted_as_a_save_is_inside_a_cgroup_full_of_file_cache() {
        use crate::family::mem::{FAKE_HOST, HOST_MARGIN_BYTES, HostFacts};
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(true);
        let fed = 1_500;
        let tip = written(dir.path(), &shape, fed, 8);
        let bytes = shape.bytes(fed).unwrap() as u64;
        let unused = 4_096;
        for (cache, admitted) in [
            (HOST_MARGIN_BYTES + bytes, true),
            (HOST_MARGIN_BYTES + bytes / 2, false),
        ] {
            let host = HostFacts::from_meminfo(
                "test",
                "MemTotal: 67108864 kB\nMemAvailable: 62914560 kB\n",
                Some(unused),
            )
            .unwrap()
            .with_reclaimable_cache(cache);
            assert!(
                host.budget() < bytes,
                "the cgroup leaves less than the entry unused"
            );
            assert_eq!(host.admit_payload(bytes, "a save").is_ok(), admitted);
            FAKE_HOST.with(|fake| *fake.borrow_mut() = Some(host));
            let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
            let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
            let mut store = store();
            disk.promote(&mut family, &mut store, &0u8, &longer(&tip));
            FAKE_HOST.with(|fake| *fake.borrow_mut() = None);
            assert_eq!(disk.tier.counters.restored, u64::from(admitted));
            assert_eq!(disk.tier.counters.missed, u64::from(!admitted));
            assert_eq!(store.snapshots().next().is_some(), admitted);
        }
    }

    #[test]
    fn many_restores_keep_one_copy_of_each_stored_entry_and_free_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(false);
        let family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        let mut writer = store();
        let tips: Vec<_> = (0..4)
            .map(|seed| {
                let tip = put(&mut writer, &shape, 1_100 + 50 * seed as usize, seed);
                disk.drain_within(&family, &writer, &PATIENT);
                tip
            })
            .collect();
        assert_eq!(disk.tier.cache.entry_count(), 4);
        drop(writer);
        // Eight requests in turn over four prompts, into a store that keeps two entries: every
        // request reads its entry again, since the store let it go two requests before.
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut store = store();
        let mut seen = Vec::new();
        for round in 0..8 {
            disk.promote(
                &mut family,
                &mut store,
                &0u8,
                &longer(&tips[round % tips.len()]),
            );
            assert_eq!(disk.tier.counters.restored, round as u64 + 1);
            assert!(store.entries_len() <= 2);
            seen.extend(
                store
                    .snapshots()
                    .map(|snapshot| Rc::downgrade(&snapshot.hold())),
            );
        }
        // The buffers still alive are the ones the store holds, and the store is their only
        // owner: an entry the store let go is freed.
        let held: HashSet<*const Vec<u8>> = store
            .snapshots()
            .map(|snapshot| Rc::as_ptr(&snapshot.hold()))
            .collect();
        let alive: Vec<Rc<Vec<u8>>> = seen.iter().filter_map(Weak::upgrade).collect();
        let alive_at: HashSet<*const Vec<u8>> = alive.iter().map(Rc::as_ptr).collect();
        assert_eq!(alive_at, held, "evicted entries are freed");
        // Each held buffer: the store, plus one upgrade per time this test saw it.
        for buffer in &alive {
            let upgrades = alive
                .iter()
                .filter(|other| Rc::ptr_eq(other, buffer))
                .count();
            assert_eq!(Rc::strong_count(buffer), 1 + upgrades);
        }
    }

    #[test]
    fn verified_catalog_advertises_valid_entries_excludes_corrupt_and_tracks_read_rate() {
        let dir = tempfile::tempdir().expect("tempdir");
        let shape = shape(true);
        let fed = 1_500usize;
        let tip = written(dir.path(), &shape, fed, 17);

        // Reopen on the same identity: entry persists and is advertised with exact byte size.
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("reopen matching load");
        let entries = disk.verified_catalog_entries(1 << 20);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].0.as_ref(), tip.as_slice());
        let expected_bytes = shape.bytes(fed).expect("shape bytes") as u64;
        assert_eq!(entries[0].1, expected_bytes);

        // Entries exceeding the session ceiling are never advertised.
        assert!(disk.verified_catalog_entries(fed - 1).is_empty());

        // Conservative estimate before first observed read, then updated after verified promote.
        let warmup_ms = disk.estimate_read_ms(expected_bytes);
        assert!(warmup_ms > 12.0, "warmup estimate must include base overhead");
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut st = store();
        disk.promote(&mut family, &mut st, &0u8, &longer(&tip));
        assert_eq!(disk.tier.counters.restored, 1);
        let observed_ms = disk.estimate_read_ms(expected_bytes);
        assert!(observed_ms.is_finite() && observed_ms > 12.0);
        drop(disk);

        // Different numeric path (foreign namespace) must never advertise this entry.
        let foreign = open(dir.path(), &shape, "card-step kv f16; rope other").expect("foreign");
        assert!(foreign.verified_catalog_entries(1 << 20).is_empty());
        drop(foreign);

        // Corrupting/deleting a stored object removes the entry from verified_catalog_entries.
        let disk2 = open(dir.path(), &shape, NUMERIC).expect("reopen");
        assert_eq!(disk2.verified_catalog_entries(1 << 20).len(), 1);
        let objs = object_files(dir.path());
        assert!(!objs.is_empty());
        std::fs::remove_file(&objs[0]).expect("remove object");
        assert!(
            disk2.verified_catalog_entries(1 << 20).is_empty(),
            "missing object must prevent advertising disk entry to SLO"
        );
    }
}
