use super::{BlockBacking, BlockReaderKind, BlockSlotState, LayerBlockTable, LogicalBlockKind};

const BYTES: u64 = 16;
const EXPERTS: u32 = 8;
const SLOTS: usize = 3;

#[derive(Clone, Copy, Debug)]
enum Op {
    Read(u32),
    Release(usize),
    Unpublish(u32),
    Replace(u32, u32),
    // First change is provisionally legal; the second uses the removed expert
    // as an outgoing id and must roll the entire batch back.
    CancelBatch(u32, u32),
    Stage(u32, bool),
}

#[derive(Clone, Copy, Debug)]
struct Owner {
    expert: u32,
    readers: u32,
    visible: bool,
}

fn replay(ops: &[Op], corrupt: bool) -> Result<(), usize> {
    let mut table = LayerBlockTable::new_indexed(
        [4; 8],
        LogicalBlockKind::RoutedExpert,
        7,
        EXPERTS as usize,
        SLOTS,
    );
    let mut model = [None; SLOTS];
    for (slot, expert) in (0..SLOTS).zip(0..EXPERTS) {
        table.stage_block(slot, expert, BYTES, 0, 0).unwrap();
        table.publish_block(slot).unwrap();
        model[slot] = Some(Owner {
            expert,
            readers: 0,
            visible: true,
        });
    }

    for (at, &op) in ops.iter().enumerate() {
        let epoch = at as u64 + 1;
        let protected: [_; SLOTS] = std::array::from_fn(|slot| {
            model[slot]
                .filter(|m| m.readers != 0)
                .and_then(|_| table.slot_descriptor(slot).map(|desc| desc.backing))
        });
        // A retained generation keeps its physical slot but doesn't own the current name.
        let visible = |e| {
            model
                .iter()
                .position(|x| x.is_some_and(|m| m.visible && m.expert == e))
        };
        let kind = BlockReaderKind::Compute;
        let mut valid;
        match op {
            Op::Read(e) => {
                if let Some(i) = visible(e) {
                    let m = model[i].as_mut().unwrap();
                    m.readers += 1;
                    valid = table.acquire_slot_reader(i, kind, epoch).ok() == Some(m.readers);
                } else {
                    valid = table.acquire_reader(e, epoch).is_err();
                }
            }
            Op::Release(i) => {
                let expected = model[i].as_mut().filter(|x| x.readers > 0).map(|m| {
                    m.readers -= 1;
                    let frees = m.readers == 0 && !m.visible;
                    (m.readers, frees.then_some(BYTES))
                });
                if expected == Some((0, Some(BYTES))) {
                    model[i] = None;
                }
                valid = table.release_slot_reader(i, kind).ok() == expected;
            }
            Op::Unpublish(e) => {
                let expected = visible(e).map(|i| {
                    let m = model[i].as_mut().unwrap();
                    m.visible = false;
                    let freed = (m.readers == 0).then_some(BYTES);
                    if freed.is_some() {
                        model[i] = None;
                    }
                    (i, freed)
                });
                valid = table.unpublish_block(e).ok() == expected;
            }
            Op::Replace(out, incoming) | Op::CancelBatch(out, incoming) => {
                if let Some(i) = visible(out) {
                    let replace = model[i].unwrap().readers == 0
                        && incoming < EXPERTS
                        && visible(incoming).is_none();
                    let before = table.clone();
                    if matches!(op, Op::CancelBatch(..)) {
                        valid = table
                            .apply_slot_moves(
                                &[(i, out, incoming), (i, out, incoming)],
                                BYTES,
                                0,
                                epoch,
                            )
                            .is_err()
                            && table == before;
                    } else {
                        let result = table.apply_slot_moves(&[(i, out, incoming)], BYTES, 0, epoch);
                        valid = if replace {
                            model[i] = Some(Owner {
                                expert: incoming,
                                readers: 0,
                                visible: true,
                            });
                            result.ok() == Some(0)
                        } else {
                            result.is_err() && table == before
                        };
                    }
                } else {
                    valid = table
                        .migrate_block_in_place(out, incoming, BYTES, 0, epoch)
                        .is_err();
                }
            }
            Op::Stage(e, publish) => {
                let expected = if e < EXPERTS && visible(e).is_none() {
                    model.iter().position(Option::is_none)
                } else {
                    None
                };
                let staged = table.stage_block_auto(e, BYTES, 0, epoch, epoch + 1, epoch);
                valid = staged.as_ref().ok().map(|r| r.0) == expected;
                if let Ok((i, _)) = staged {
                    if publish {
                        valid &= table.publish_block(i).is_ok();
                        model[i] = Some(Owner {
                            expert: e,
                            readers: 0,
                            visible: true,
                        });
                    } else {
                        valid &= table.abort_stage(i).ok() == Some(BYTES);
                    }
                }
            }
        }
        let used = model.iter().flatten().count() as u64 * BYTES;
        let readers: u32 = model.iter().flatten().map(|m| m.readers).sum();
        if !valid
            || table.check_invariants().is_err()
            || table.occupied_slot_bytes() != used + if corrupt && readers != 0 { BYTES } else { 0 }
            || table.total_active_readers() != readers
            || model.iter().enumerate().any(|(slot, owner)| {
                match (owner, table.slot_descriptor(slot)) {
                    (None, None) => false,
                    (Some(owner), Some(desc)) => {
                        let state = if owner.visible {
                            BlockSlotState::Resident
                        } else {
                            BlockSlotState::Draining
                        };
                        let fresh = !owner.visible
                            || model.iter().enumerate().all(|(other, old)| {
                                if !old.is_some_and(|m| !m.visible && m.expert == owner.expert) {
                                    return true;
                                }
                                matches!(
                                    (desc.backing, table.slot_descriptor(other).map(|d| d.backing)),
                                    (BlockBacking::DeviceSlot { generation: new, .. },
                                     Some(BlockBacking::DeviceSlot { generation: retired, .. }))
                                        if new > retired
                                )
                            });
                        !fresh
                            || desc.id.block != owner.expert
                            || desc.byte_len != BYTES
                            || desc.state != state
                            || desc.compute_readers != owner.readers
                            || protected[slot].is_some_and(|backing| desc.backing != backing)
                    }
                    _ => true,
                }
            })
            || (0..EXPERTS).any(|e| {
                table.slot_of(e)
                    != model
                        .iter()
                        .position(|m| m.is_some_and(|m| m.visible && m.expert == e))
            })
        {
            return Err(at);
        }
    }
    Ok(())
}

// Delete contiguous chunks while preserving failure. Operations are explicit,
// so changing a prefix cannot silently reseed or change the remaining operations.
fn shrink(mut ops: Vec<Op>, corrupt: bool) -> Vec<Op> {
    let mut width = ops.len().div_ceil(2);
    while width > 0 {
        let mut i = 0;
        while i < ops.len() {
            let mut trial = ops.clone();
            trial.drain(i..(i + width).min(ops.len()));
            if replay(&trial, corrupt).is_err() {
                ops = trial;
            } else {
                i += width;
            }
        }
        width /= 2;
    }
    ops
}

#[test]
fn generated_replacement_preserves_protected_backing_and_rolls_back() {
    for seed in [1_u64, 73, 0x51a7_c4e2_9b3d_1047, u64::MAX] {
        let mut rng = seed;
        let mut ops = vec![
            Op::Read(1),
            Op::Replace(1, 5),
            Op::Unpublish(1),
            Op::Stage(5, true),
            Op::Release(1),
            Op::Stage(5, false),
            Op::Stage(5, true),
            Op::CancelBatch(5, 6),
            Op::Replace(5, 6),
            Op::Replace(6, 5),
            Op::Replace(5, 6),
            // Publish a new generation while the retired generation is still read-pinned.
            Op::Unpublish(2),
            Op::Read(0),
            Op::Unpublish(0),
            Op::Stage(0, true),
            Op::Release(0),
        ];
        for _ in 0..4096 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let e = ((rng >> 34) % 10) as u32;
            let v = ((rng >> 46) % 10) as u32;
            ops.push(match (rng >> 55) % 6 {
                0 => Op::Read(e),
                1 => Op::Release((v as usize) % SLOTS),
                2 => Op::Unpublish(e),
                3 => Op::Replace(e, v),
                4 => Op::CancelBatch(e, v),
                _ => Op::Stage(e, v.is_multiple_of(2)),
            });
        }
        if let Err(at) = replay(&ops, false) {
            panic!(
                "seed={seed:#x} step={at} minimized={:?}",
                shrink(ops[..=at].to_vec(), false)
            );
        }
        assert_eq!(
            shrink(ops[..4].to_vec(), true).len(),
            1,
            "bad accounting must shrink to one reader"
        );
    }
}
