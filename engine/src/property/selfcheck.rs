//! Harness self-checks: the reducer must be minimal, and realistic accounting defects must be
//! detected and shrunk to a short literal sequence.

use super::model::run_sequence;
use super::report::stable_seed;
use super::resource_ledger::{Cat, Defect, Dom, LedgerWorld, Op, Topology};
use super::shrink::{assert_one_minimal, ddmin};

fn fails_with_defect(ops: &[Op], defect: Defect) -> bool {
    let mut world = LedgerWorld::new(
        Topology::Discrete {
            device: 1024,
            host: 2048,
        },
        defect,
    );
    run_sequence(&mut world, ops).is_err()
}

#[test]
fn stable_seed_is_deterministic_and_per_property() {
    assert_eq!(
        stable_seed("resource_ledger.discrete"),
        stable_seed("resource_ledger.discrete")
    );
    assert_ne!(
        stable_seed("resource_ledger.discrete"),
        stable_seed("resource_ledger.unified")
    );
}

#[test]
fn ddmin_finds_a_one_minimal_subsequence() {
    let values = [1u8, 2, 3, 4, 5];
    let shrunk = ddmin(&values, |candidate| {
        candidate.contains(&3) && candidate.contains(&4)
    });
    assert_eq!(shrunk.value, vec![3, 4]);
    assert!(shrunk.attempts > 1);
    assert_one_minimal(&shrunk.value, |candidate| {
        candidate.contains(&3) && candidate.contains(&4)
    });
}

#[test]
fn a_clean_reservation_and_allocation_sequence_passes() {
    let ops = vec![
        Op::Reserve {
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
            bytes: 64,
        },
        Op::CommitFull { res: 0 },
        Op::UpdateOccupancy {
            alloc: 0,
            occupied: 32,
            live: 32,
        },
        Op::DropAllocation { alloc: 0 },
        Op::Reserve {
            owner: 1,
            dom: Dom(1),
            cat: Cat(1),
            bytes: 32,
        },
        Op::CancelReservation { res: 1 },
    ];
    let mut world = LedgerWorld::new(
        Topology::Discrete {
            device: 1024,
            host: 2048,
        },
        Defect::None,
    );
    run_sequence(&mut world, &ops).expect("clean sequence must satisfy every invariant");
}

#[test]
fn a_forgotten_reservation_release_is_detected_and_shrunk() {
    let ops = vec![
        Op::Reserve {
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
            bytes: 64,
        },
        Op::Reserve {
            owner: 1,
            dom: Dom(1),
            cat: Cat(1),
            bytes: 32,
        },
        Op::CancelReservation { res: 0 },
        Op::DropAllocation { alloc: 0 },
    ];
    assert!(
        fails_with_defect(&ops, Defect::ForgetReservationOnCancel),
        "the harness must detect a reservation release that never happened"
    );
    let shrunk = ddmin(&ops, |candidate| {
        fails_with_defect(candidate, Defect::ForgetReservationOnCancel)
    });
    assert_eq!(
        shrunk.value.len(),
        2,
        "a credit leak needs only a reserve and the forgotten cancel: {:?}",
        shrunk.value
    );
    assert!(matches!(shrunk.value[0], Op::Reserve { .. }));
    assert!(matches!(shrunk.value[1], Op::CancelReservation { .. }));
    assert_one_minimal(&shrunk.value, |candidate| {
        fails_with_defect(candidate, Defect::ForgetReservationOnCancel)
    });
}

#[test]
fn a_forgotten_allocation_release_is_detected_and_shrunk() {
    let ops = vec![
        Op::Reserve {
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
            bytes: 64,
        },
        Op::CommitFull { res: 0 },
        Op::UpdateOccupancy {
            alloc: 0,
            occupied: 32,
            live: 32,
        },
        Op::DropAllocation { alloc: 0 },
    ];
    assert!(
        fails_with_defect(&ops, Defect::ForgetAllocationOnDrop),
        "the harness must detect a backing release that never happened"
    );
    let shrunk = ddmin(&ops, |candidate| {
        fails_with_defect(candidate, Defect::ForgetAllocationOnDrop)
    });
    assert_eq!(
        shrunk.value.len(),
        3,
        "a backing leak needs reserve, commit, and the forgotten drop: {:?}",
        shrunk.value
    );
    assert_one_minimal(&shrunk.value, |candidate| {
        fails_with_defect(candidate, Defect::ForgetAllocationOnDrop)
    });
}
