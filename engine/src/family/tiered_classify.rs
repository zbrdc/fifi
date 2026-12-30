//! The reference of the device classification of one layer (TCAP C2): what the `tiered_classify`
//! kernel computes from the router's picks and the layer's slot table row.
//!
//! WHAT: [`classify_reference`] maps each pick to a bank slot or to the dummy read (slot 0, weight
//! +0.0). It collects the misses in pick order, logs the raw picks, and flags a route the host
//! would refuse. WHY: the host classification (`TieredHost::begin_layer`) moves onto the device
//! so that the tiered token can be captured. This function is the host-side oracle that the kernel,
//! the device tests and the host must agree with. No CUDA type appears here. Staged for the tiered
//! step of the TCAP design (commits C2 and C6).

/// Bit of the tiered word the classification sets for a route the host would refuse. Those routes
/// are an id outside the layer (below -1 included, as in `TieredHost`'s route check). They also
/// are a repeated pick, a table slot outside the bank, or a non-finite weight.
pub const ROUTE_INVALID: i32 = 4;

/// The ids and the weights of a layer differ in length: the reference refuses the call instead of
/// classifying the shorter list, as `TieredHost::begin_layer` refuses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LengthMismatch {
    pub ids: usize,
    pub weights: usize,
}

#[cfg(test)]
pub fn word_after(layer: usize, previous: i32, layer_word: i32) -> i32 {
    if layer == 0 {
        layer_word
    } else {
        previous | layer_word
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Classified {
    /// The bank slot of each pick for the expert launches. A resident pick maps to its slot, and a
    /// miss maps to slot 0. The router-fault id -1 and an invalid pick map to -1.
    pub slot_ids: Vec<i32>,
    /// The combine weight of each pick: the router weight, +0.0 for a miss.
    pub weights: Vec<f32>,
    /// The router's picks as they came, `(id, weight)` in rank order: the route log.
    pub log: Vec<(i32, f32)>,
    /// The misses `(expert id, router weight)` in pick order: the request of the CPU server.
    pub misses: Vec<(i32, f32)>,
    /// [`ROUTE_INVALID`] for a refused pick, else 0. It is the word of THIS layer. See `word_after`
    /// for the token's word.
    pub word: i32,
}

impl Classified {
    /// True for fields that are all equal bit for bit. Weights and log weights compare by
    /// `to_bits`, so a +0.0 rule violated as -0.0 differs and a NaN equals the same NaN. The
    /// derived `PartialEq` is not enough for a device comparison.
    #[cfg(test)]
    pub fn same_bits(&self, other: &Self) -> bool {
        let pairs = |a: &[(i32, f32)], b: &[(i32, f32)]| {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| x.0 == y.0 && x.1.to_bits() == y.1.to_bits())
        };
        let bits = |v: &[f32]| v.iter().map(|w| w.to_bits()).collect::<Vec<u32>>();
        self.slot_ids == other.slot_ids
            && bits(&self.weights) == bits(&other.weights)
            && pairs(&self.log, &other.log)
            && pairs(&self.misses, &other.misses)
            && self.word == other.word
    }
}

/// Classifies one layer. `slot_row[e]` is the bank slot of expert `e` or -1 (see
/// `TieredHost::slot_row`). `slots` is the bank size. A pick with `id == -1` (the router fault)
/// passes through as `(-1, w)`. Invalid picks give `(-1, w)` and set [`ROUTE_INVALID`]. An id
/// below -1 or at or above `slot_row.len()` is invalid, as is an expert picked twice. A table slot
/// outside `0..slots` and a non-finite weight are also invalid. A table slot below -1 is refused
/// beyond what the design text lists. The kernel of TCAP C2b must implement every refusal above
/// identically. An id below -1 is in the design text, so only the table-slot refusal goes beyond
/// it. A miss next to a refused pick is still listed and still published. For example, `[1, 1]`
/// with expert 1 missing lists `(1, w0)` AND sets [`ROUTE_INVALID`] for the repeat. The reason is
/// that the token fails on the word later and the kernel does not look ahead. Returns `Err` for
/// lists of different lengths. The function does not bound the number of picks. The kernel takes
/// `top_k <= 12` as a launch argument (the served models use 8 and 10).
pub fn classify_reference(
    slot_row: &[i32],
    slots: usize,
    ids: &[i32],
    weights: &[f32],
) -> Result<Classified, LengthMismatch> {
    if ids.len() != weights.len() {
        return Err(LengthMismatch {
            ids: ids.len(),
            weights: weights.len(),
        });
    }
    let mut out = Classified {
        slot_ids: Vec::with_capacity(ids.len()),
        weights: Vec::with_capacity(ids.len()),
        log: Vec::with_capacity(ids.len()),
        misses: Vec::new(),
        word: 0,
    };
    for (i, (&id, &weight)) in ids.iter().zip(weights).enumerate() {
        out.log.push((id, weight));
        if id == -1 {
            out.slot_ids.push(-1);
            out.weights.push(weight);
            continue;
        }
        let expert = usize::try_from(id).ok().filter(|&e| e < slot_row.len());
        let repeated = ids[..i].contains(&id);
        let slot = expert.map(|e| slot_row[e]);
        let invalid = expert.is_none()
            || repeated
            || !weight.is_finite()
            || slot.is_some_and(|s| s < -1 || s >= slots as i32);
        if invalid {
            out.slot_ids.push(-1);
            out.weights.push(weight);
            out.word |= ROUTE_INVALID;
        } else if slot == Some(-1) {
            out.slot_ids.push(0);
            out.weights.push(0.0);
            out.misses.push((id, weight));
        } else {
            out.slot_ids.push(slot.unwrap_or(-1));
            out.weights.push(weight);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROW: [i32; 6] = [2, -1, 0, -1, 1, -1];

    struct Refusal {
        what: &'static str,
        row: [i32; 6],
        ids: [i32; 3],
        weights: [f32; 3],
        refused: usize,
    }

    fn run(ids: &[i32], weights: &[f32]) -> Classified {
        classify_reference(&ROW, 3, ids, weights).unwrap()
    }

    #[test]
    fn hits_map_to_their_slot_and_misses_to_the_dummy_read_in_pick_order() {
        let got = run(&[4, 1, 0, 5], &[0.4, 0.3, 0.2, 0.1]);
        assert_eq!(got.slot_ids, vec![1, 0, 2, 0]);
        assert_eq!(got.weights, vec![0.4, 0.0, 0.2, 0.0]);
        assert_eq!(got.misses, vec![(1, 0.3), (5, 0.1)]);
        assert_eq!(got.log, vec![(4, 0.4), (1, 0.3), (0, 0.2), (5, 0.1)]);
        assert_eq!(got.word, 0);
        assert_eq!(got.weights[1].to_bits(), 0.0f32.to_bits(), "+0.0, not -0.0");
    }

    /// A 512-expert, 10-pick shape. The reference does not bound the picks, so ten classify like eight.
    #[test]
    fn ten_picks_over_512_experts_classify_by_the_same_rule() {
        let mut row = vec![-1i32; 512];
        for (slot, expert) in [3usize, 100, 257, 511].into_iter().enumerate() {
            row[expert] = slot as i32;
        }
        let ids = [511, 7, 3, 100, 8, 257, 9, 10, 11, 12];
        let weights: Vec<f32> = (1..=10).map(|k| k as f32 / 100.0).collect();
        let got = classify_reference(&row, 4, &ids, &weights).unwrap();
        assert_eq!(got.slot_ids, vec![3, 0, 0, 1, 0, 2, 0, 0, 0, 0]);
        let expected_weights = [0.01f32, 0.0, 0.03, 0.04, 0.0, 0.06, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(got.weights.len(), 10);
        for (got, want) in got.weights.iter().zip(expected_weights) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        let missed: Vec<i32> = got.misses.iter().map(|&(id, _)| id).collect();
        assert_eq!(missed, vec![7, 8, 9, 10, 11, 12], "misses in pick order");
        assert_eq!(got.log.len(), 10);
        assert_eq!(got.word, 0);
    }

    #[test]
    fn misses_keep_pick_order_not_id_order() {
        // Ids descend: a miss list sorted by expert id would reverse it.
        let got = run(&[5, 3, 1], &[0.5, 0.3, 0.2]);
        assert_eq!(got.misses, vec![(5, 0.5), (3, 0.3), (1, 0.2)]);
    }

    #[test]
    fn the_router_fault_id_passes_through_without_the_invalid_bit() {
        let got = run(&[-1, -1], &[0.0, f32::NAN]);
        assert_eq!(got.slot_ids, vec![-1, -1]);
        assert_eq!(
            got.word, 0,
            "a faulted row is the router's own status, not an invalid route"
        );
        assert!(got.misses.is_empty());
        let logged: Vec<i32> = got.log.iter().map(|&(id, _)| id).collect();
        assert_eq!(logged, vec![-1, -1], "the log keeps the fault id");
    }

    #[test]
    fn every_refused_route_sets_the_invalid_bit_keeps_the_refused_weight_and_leaves_the_other_picks_alone()
     {
        let nan = f32::NAN;
        let case = |what, row, ids, weights, refused| Refusal {
            what,
            row,
            ids,
            weights,
            refused,
        };
        let cases = [
            case("id below -1", ROW, [4, -2, 0], [0.5, 0.25, 0.25], 1),
            case("id past the layer", ROW, [4, 6, 0], [0.5, 0.25, 0.25], 1),
            case("pick twice", ROW, [4, 0, 4], [0.5, 0.25, 0.25], 2),
            case("non-finite weight", ROW, [4, 0, 2], [0.5, nan, 0.25], 1),
            case(
                "infinite weight",
                ROW,
                [4, 0, 2],
                [0.5, f32::INFINITY, 0.25],
                1,
            ),
            case(
                "slot outside the bank",
                [3, -1, 0, -1, 1, -1],
                [4, 0, 2],
                [0.5, 0.25, 0.25],
                1,
            ),
        ];
        for Refusal {
            what,
            row,
            ids,
            weights,
            refused,
        } in cases
        {
            let got = classify_reference(&row, 3, &ids, &weights).unwrap();
            assert_eq!(got.word, ROUTE_INVALID, "{what}");
            assert!(got.misses.is_empty(), "{what}: a refused pick is no miss");
            let logged: Vec<i32> = got.log.iter().map(|&(id, _)| id).collect();
            assert_eq!(logged, ids, "{what}: the log keeps every pick as it came");
            for i in 0..ids.len() {
                let (slot, weight) = if i == refused {
                    (-1, weights[i]) // the refused pick keeps its router weight, not 0.0
                } else {
                    (row[ids[i] as usize], weights[i])
                };
                assert_eq!(got.slot_ids[i], slot, "{what}: slot of pick {i}");
                assert_eq!(
                    got.weights[i].to_bits(),
                    weight.to_bits(),
                    "{what}: weight of pick {i}"
                );
            }
        }
        let control = run(&[4, 0], &[0.5, 0.5]);
        assert_eq!(control.word, 0, "the control route is valid");
    }

    #[test]
    fn a_miss_beside_a_refused_pick_is_still_listed_and_published() {
        // ROW: expert 1 is missing. The repeat of expert 1 is refused, the first pick is a miss.
        let got = run(&[1, 1], &[0.6, 0.4]);
        assert_eq!(got.word, ROUTE_INVALID);
        assert_eq!(got.slot_ids, vec![0, -1]);
        assert_eq!(
            got.misses,
            vec![(1, 0.6)],
            "the first pick is a miss, the repeat is not"
        );
        let weights: Vec<u32> = got.weights.iter().map(|w| w.to_bits()).collect();
        assert_eq!(weights, vec![0.0f32.to_bits(), 0.4f32.to_bits()]);
    }

    #[test]
    fn a_slot_in_the_table_below_minus_one_is_refused() {
        let mut row = ROW;
        row[4] = -2;
        let got = classify_reference(&row, 3, &[4], &[1.0]).unwrap();
        assert_eq!((got.slot_ids, got.word), (vec![-1], ROUTE_INVALID));
    }

    #[test]
    fn lists_of_different_lengths_are_refused() {
        assert_eq!(
            classify_reference(&ROW, 3, &[4, 0], &[1.0]),
            Err(LengthMismatch { ids: 2, weights: 1 })
        );
        assert_eq!(
            classify_reference(&ROW, 3, &[4], &[0.5, 0.5]),
            Err(LengthMismatch { ids: 1, weights: 2 })
        );
    }

    #[test]
    fn the_word_of_a_token_clears_at_layer_zero_and_ors_after() {
        assert_eq!(
            word_after(0, 0xff, 0),
            0,
            "layer 0 starts the token: the old word is gone"
        );
        assert_eq!(word_after(0, 0xff, ROUTE_INVALID), ROUTE_INVALID);
        assert_eq!(
            word_after(1, ROUTE_INVALID, 0),
            ROUTE_INVALID,
            "a clean layer keeps the bit"
        );
        assert_eq!(word_after(7, 1, ROUTE_INVALID), 1 | ROUTE_INVALID);
    }

    #[test]
    fn same_bits_tells_the_zero_signs_apart_and_equates_a_nan_with_itself() {
        let a = run(&[1, 4], &[0.5, 0.5]);
        assert!(a.same_bits(&a.clone()));
        let mut negative_zero = a.clone();
        negative_zero.weights[0] = -0.0;
        assert_eq!(
            a, negative_zero,
            "the derived PartialEq cannot see the sign of zero"
        );
        assert!(!a.same_bits(&negative_zero));
        let faulted = run(&[-1], &[f32::NAN]);
        assert_ne!(faulted, faulted.clone(), "NaN != NaN under PartialEq");
        assert!(faulted.same_bits(&faulted.clone()));
        let mut other_word = a.clone();
        other_word.word = ROUTE_INVALID;
        assert!(!a.same_bits(&other_word));
        // One case per clause: each field differing alone must tell the two apart.
        let with_miss = run(&[1, 4], &[0.5, 0.5]);
        let mut slot = with_miss.clone();
        slot.slot_ids[1] += 1;
        assert!(!with_miss.same_bits(&slot), "slot_ids");
        let mut logged_id = with_miss.clone();
        logged_id.log[0].0 += 1;
        assert!(!with_miss.same_bits(&logged_id), "log id");
        let mut logged_weight = with_miss.clone();
        logged_weight.log[0].1 = f32::from_bits(logged_weight.log[0].1.to_bits() + 1);
        assert!(!with_miss.same_bits(&logged_weight), "log weight");
        let mut miss_id = with_miss.clone();
        miss_id.misses[0].0 += 1;
        assert!(!with_miss.same_bits(&miss_id), "miss id");
        let mut miss_weight = with_miss.clone();
        miss_weight.misses[0].1 = f32::from_bits(miss_weight.misses[0].1.to_bits() + 1);
        assert!(!with_miss.same_bits(&miss_weight), "miss weight");
        let mut shorter = with_miss.clone();
        shorter.misses.clear();
        assert!(!with_miss.same_bits(&shorter), "miss count");
        let mut short_log = with_miss.clone();
        short_log.log.pop();
        assert!(!with_miss.same_bits(&short_log), "log length");
    }
}
