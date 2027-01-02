//! Staged host reference of the donor/consumer attention rule (#644, S2).
//!
//! The rule is `sliding_1c` of the LastKV release. A consumer query row reads two zones of K/V.
//! The own zone holds the consumer's K/V for the last `window` positions and the first `sink`
//! positions. The donor zone holds the donor's K/V from `sink` up to the row minus `window`.
//! Together the two zones cover the whole prefix once. No executor reads this module yet.

#[cfg(test)]
pub(crate) mod rule {
    /// The positions one consumer query row reads, each list ascending.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct Zones {
        /// Positions read from the consumer's own K/V.
        pub(crate) own: Vec<usize>,
        /// Positions read from the donor's K/V.
        pub(crate) donor: Vec<usize>,
    }

    /// The zones of query row `row` for a window of `window` positions and `sink` positions.
    /// A zero `window` counts as one position.
    pub(crate) fn zones(row: usize, window: usize, sink: usize) -> Zones {
        let window = window.max(1);
        let pinned = sink.min(row + 1);
        let first = (row + 1).saturating_sub(window).max(pinned);
        let own = (0..pinned).chain(first..=row).collect();
        let donor = row
            .checked_sub(window)
            .filter(|last| *last >= sink)
            .map(|last| (sink..=last).collect())
            .unwrap_or_default();
        Zones { own, donor }
    }
}

#[cfg(test)]
pub(crate) mod reference {
    use super::rule::zones;
    use crate::kernels::attention_reference::oracle::sdpa_f64;

    /// The geometry of one consumer layer's two-zone attention.
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct Geometry {
        /// Query rows, one per position.
        pub(crate) rows: usize,
        /// Query heads.
        pub(crate) hq: usize,
        /// Values per head.
        pub(crate) d: usize,
        /// Query heads per K/V head.
        pub(crate) gqa: usize,
        /// The score scale.
        pub(crate) scale: f64,
        /// Positions of the own window.
        pub(crate) window: usize,
        /// Sink positions, counted from the start of the prefix.
        pub(crate) sink: usize,
    }

    impl Geometry {
        /// The K/V head count.
        pub(crate) fn hkv(&self) -> usize {
            self.hq / self.gqa
        }
    }

    /// One zone's share of a query row: the weighted mean of its values and the log of its
    /// summed weights.
    pub(crate) struct Partial {
        /// The weighted mean of the zone's values.
        pub(crate) out: Vec<f64>,
        /// The zone's largest score plus the log of its summed weights.
        pub(crate) lse: f64,
    }

    /// The partial of one query head over `positions` of a dense K/V cache. `None` for no position.
    pub(crate) fn zone_partial(
        q: &[f64],
        k: &[f64],
        v: &[f64],
        hkv: usize,
        kv: usize,
        scale: f64,
        positions: &[usize],
    ) -> Option<Partial> {
        let d = q.len();
        let score = |pos: usize| -> f64 {
            let base = (pos * hkv + kv) * d;
            q.iter()
                .zip(&k[base..base + d])
                .map(|(a, b)| a * b)
                .sum::<f64>()
                * scale
        };
        let top = positions
            .iter()
            .map(|&pos| score(pos))
            .fold(f64::NEG_INFINITY, f64::max);
        if top == f64::NEG_INFINITY {
            return None;
        }
        let mut denom = 0.0;
        let mut acc = vec![0.0; d];
        for &pos in positions {
            let weight = (score(pos) - top).exp();
            denom += weight;
            let base = (pos * hkv + kv) * d;
            for dd in 0..d {
                acc[dd] += weight * v[base + dd];
            }
        }
        Some(Partial {
            out: acc.into_iter().map(|a| a / denom).collect(),
            lse: top + denom.ln(),
        })
    }

    /// The online-softmax merge of the own partial with the donor partial, the donor first.
    pub(crate) fn merge(donor: Option<Partial>, own: Partial) -> Vec<f64> {
        let Some(donor) = donor else {
            return own.out;
        };
        let top = donor.lse.max(own.lse);
        let wd = (donor.lse - top).exp();
        let wo = (own.lse - top).exp();
        let sum = wd + wo;
        donor
            .out
            .iter()
            .zip(&own.out)
            .map(|(a, b)| (wd * a + wo * b) / sum)
            .collect()
    }

    /// The donor-zone adapter of the release. One linear map over all K/V heads scores the keys.
    /// One more maps the values. A gated low-rank residual per query head completes it.
    pub(crate) struct Adapter {
        /// K/V heads.
        pub(crate) hkv: usize,
        /// Query heads per K/V head.
        pub(crate) gqa: usize,
        /// Values per head.
        pub(crate) d: usize,
        /// Rank of the dynamic residual. Zero leaves it out.
        pub(crate) rank: usize,
        /// `[hkv * d, hkv * d]`, row-major.
        pub(crate) m_k: Vec<f64>,
        /// `[hkv * d, hkv * d]`, row-major.
        pub(crate) m_v: Vec<f64>,
        /// `[hq, d, rank]`, row-major.
        pub(crate) dynq_w1: Vec<f64>,
        /// `[hq, d, rank]`, row-major.
        pub(crate) dynq_w3: Vec<f64>,
        /// `[hq, rank, d]`, row-major.
        pub(crate) dynq_w2: Vec<f64>,
        /// `[hq, d, rank]`, row-major.
        pub(crate) dyno_w1: Vec<f64>,
        /// `[hq, d, rank]`, row-major.
        pub(crate) dyno_wq: Vec<f64>,
        /// `[hq, rank, d]`, row-major.
        pub(crate) dyno_w2: Vec<f64>,
    }

    impl Adapter {
        /// The query the donor zone scores: the raw query under `m_k^T`, plus the residual.
        pub(crate) fn project_query(&self, row: &[f64], h: usize) -> Vec<f64> {
            let flat = self.group(row, h);
            let mut past = block_t(&flat, &self.m_k, h / self.gqa, self.d);
            if self.rank > 0 {
                let norm = rms(&row[h * self.d..(h + 1) * self.d]);
                let h1 = matvec(
                    &norm,
                    self.head_weights(&self.dynq_w1, h, self.d * self.rank),
                    self.d,
                    self.rank,
                );
                let h3 = matvec(
                    &norm,
                    self.head_weights(&self.dynq_w3, h, self.d * self.rank),
                    self.d,
                    self.rank,
                );
                let gate: Vec<f64> = h1.iter().zip(&h3).map(|(a, b)| silu(*a) * b).collect();
                let dq = matvec(
                    &gate,
                    self.head_weights(&self.dynq_w2, h, self.rank * self.d),
                    self.rank,
                    self.d,
                );
                for (p, add) in past.iter_mut().zip(&dq) {
                    *p += add;
                }
            }
            past
        }

        /// The donor zone's output under `m_v`, plus the residual. `group_out` holds the donor
        /// outputs of `h`'s group, K/V head by head. `donor_out` and `raw` are head `h`'s own.
        pub(crate) fn project_output(
            &self,
            group_out: &[f64],
            donor_out: &[f64],
            raw: &[f64],
            h: usize,
        ) -> Vec<f64> {
            let mut mapped = block(group_out, &self.m_v, h / self.gqa, self.d);
            if self.rank > 0 {
                let on = rms(donor_out);
                let qn = rms(raw);
                let g1 = matvec(
                    &on,
                    self.head_weights(&self.dyno_w1, h, self.d * self.rank),
                    self.d,
                    self.rank,
                );
                let gq = matvec(
                    &qn,
                    self.head_weights(&self.dyno_wq, h, self.d * self.rank),
                    self.d,
                    self.rank,
                );
                let gate: Vec<f64> = g1.iter().zip(&gq).map(|(a, b)| silu(*a) * b).collect();
                let delta = matvec(
                    &gate,
                    self.head_weights(&self.dyno_w2, h, self.rank * self.d),
                    self.rank,
                    self.d,
                );
                for (m, add) in mapped.iter_mut().zip(&delta) {
                    *m += add;
                }
            }
            mapped
        }

        /// The K/V heads of query head `h`'s group, head by head.
        fn group(&self, row: &[f64], h: usize) -> Vec<f64> {
            let g = h % self.gqa;
            (0..self.hkv)
                .flat_map(|kv| {
                    let base = (kv * self.gqa + g) * self.d;
                    row[base..base + self.d].iter().copied()
                })
                .collect()
        }

        /// Head `h`'s slice of a weight tensor that holds `per_head` values per head.
        fn head_weights<'a>(&self, weights: &'a [f64], h: usize, per_head: usize) -> &'a [f64] {
            &weights[h * per_head..]
        }

        /// An adapter with the linear maps only.
        pub(crate) fn linear(
            hkv: usize,
            gqa: usize,
            d: usize,
            m_k: Vec<f64>,
            m_v: Vec<f64>,
        ) -> Self {
            Self {
                hkv,
                gqa,
                d,
                rank: 0,
                m_k,
                m_v,
                dynq_w1: Vec::new(),
                dynq_w3: Vec::new(),
                dynq_w2: Vec::new(),
                dyno_w1: Vec::new(),
                dyno_wq: Vec::new(),
                dyno_w2: Vec::new(),
            }
        }
    }

    /// K/V head `kv`'s block of `flat @ m` for a row-major map `m` over all K/V heads.
    pub(crate) fn block(flat: &[f64], m: &[f64], kv: usize, d: usize) -> Vec<f64> {
        let n = flat.len();
        (0..d)
            .map(|j| {
                flat.iter()
                    .enumerate()
                    .map(|(i, x)| x * m[i * n + kv * d + j])
                    .sum()
            })
            .collect()
    }

    /// K/V head `kv`'s block of `flat @ m^T` for a row-major map `m` over all K/V heads.
    pub(crate) fn block_t(flat: &[f64], m: &[f64], kv: usize, d: usize) -> Vec<f64> {
        let n = flat.len();
        (0..d)
            .map(|j| {
                flat.iter()
                    .enumerate()
                    .map(|(i, x)| x * m[(kv * d + j) * n + i])
                    .sum()
            })
            .collect()
    }

    /// `x @ w` for a row-major `w` of `[rows, cols]`.
    pub(crate) fn matvec(x: &[f64], w: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        (0..cols)
            .map(|c| (0..rows).map(|r| x[r] * w[r * cols + c]).sum())
            .collect()
    }

    /// The root-mean-square norm of one head's values, with the release's epsilon.
    pub(crate) fn rms(x: &[f64]) -> Vec<f64> {
        let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let inv = 1.0 / (mean + 1e-6).sqrt();
        x.iter().map(|v| v * inv).collect()
    }

    /// The SiLU gate of the release.
    pub(crate) fn silu(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    /// The consumer attention of every query row: the own zone and the donor zone, merged.
    /// Q [rows, hq, d], K/V [rows, hkv, d] for the consumer and for the donor, row-major.
    /// The adapter touches the donor zone only. Returns [rows, hq, d].
    pub(crate) fn sliding_1c_f64(
        q: &[f64],
        k_own: &[f64],
        v_own: &[f64],
        k_donor: &[f64],
        v_donor: &[f64],
        g: &Geometry,
        adapter: Option<&Adapter>,
    ) -> Vec<f64> {
        let hkv = g.hkv();
        let mut out = Vec::with_capacity(g.rows * g.hq * g.d);
        for row in 0..g.rows {
            let z = zones(row, g.window, g.sink);
            let row_q = &q[row * g.hq * g.d..(row + 1) * g.hq * g.d];
            let mut own = Vec::with_capacity(g.hq);
            let mut donor = Vec::with_capacity(g.hq);
            for h in 0..g.hq {
                let raw = &row_q[h * g.d..(h + 1) * g.d];
                let kv = h / g.gqa;
                own.push(
                    zone_partial(raw, k_own, v_own, hkv, kv, g.scale, &z.own)
                        .expect("the own zone holds the row itself"),
                );
                let past = adapter.map_or_else(|| raw.to_vec(), |a| a.project_query(row_q, h));
                donor.push(zone_partial(
                    &past, k_donor, v_donor, hkv, kv, g.scale, &z.donor,
                ));
            }
            for (h, own_h) in own.into_iter().enumerate() {
                let adapted = donor[h].as_ref().map(|p| Partial {
                    out: adapter.map_or_else(
                        || p.out.clone(),
                        |a| {
                            let group_out = group_outputs(&donor, h % g.gqa, g);
                            let raw = &row_q[h * g.d..(h + 1) * g.d];
                            a.project_output(&group_out, &p.out, raw, h)
                        },
                    ),
                    lse: p.lse,
                });
                out.extend(merge(adapted, own_h));
            }
        }
        out
    }

    /// The donor outputs of one query group, K/V head by head.
    fn group_outputs(donor: &[Option<Partial>], group: usize, g: &Geometry) -> Vec<f64> {
        (0..g.hkv())
            .flat_map(|kv| {
                donor[kv * g.gqa + group]
                    .as_ref()
                    .expect("every head of the group shares the donor zone")
                    .out
                    .iter()
                    .copied()
            })
            .collect()
    }

    /// The dense oracle: one softmax over the union of both zones, in position order.
    pub(crate) fn dense_union_f64(
        q: &[f64],
        k_own: &[f64],
        v_own: &[f64],
        k_donor: &[f64],
        v_donor: &[f64],
        g: &Geometry,
    ) -> Vec<f64> {
        let hkv = g.hkv();
        let span = hkv * g.d;
        let mut out = Vec::with_capacity(g.rows * g.hq * g.d);
        for row in 0..g.rows {
            let z = zones(row, g.window, g.sink);
            let mut k = vec![0.0; (row + 1) * span];
            let mut v = vec![0.0; (row + 1) * span];
            for (cache_k, cache_v, positions) in
                [(k_own, v_own, &z.own), (k_donor, v_donor, &z.donor)]
            {
                for &pos in positions {
                    k[pos * span..(pos + 1) * span]
                        .copy_from_slice(&cache_k[pos * span..(pos + 1) * span]);
                    v[pos * span..(pos + 1) * span]
                        .copy_from_slice(&cache_v[pos * span..(pos + 1) * span]);
                }
            }
            let qh = &q[row * g.hq * g.d..(row + 1) * g.hq * g.d];
            out.extend(sdpa_f64(
                qh,
                &k,
                &v,
                1,
                g.hq,
                row + 1,
                g.d,
                g.gqa,
                g.scale,
                row as u32,
                0,
                None,
                None,
            ));
        }
        out
    }

    /// The dense oracle for a linear adapter: one softmax per head over the union of both zones.
    /// A donor row is scored by `(q_flat @ m_k^T) @ k`. The own rows are scored by the raw query.
    /// The V map reads the donor output of every head in the query group. Each of those outputs
    /// is normalized by its own donor weights, as the donor attention of the release is.
    pub(crate) fn dense_union_adapted_f64(
        q: &[f64],
        k_own: &[f64],
        v_own: &[f64],
        k_donor: &[f64],
        v_donor: &[f64],
        g: &Geometry,
        a: &Adapter,
    ) -> Vec<f64> {
        assert_eq!(a.rank, 0, "the dense oracle covers linear adapters");
        let hkv = g.hkv();
        let span = hkv * g.d;
        let mut out = vec![0.0; g.rows * g.hq * g.d];
        for row in 0..g.rows {
            let z = zones(row, g.window, g.sink);
            let row_q = &q[row * g.hq * g.d..(row + 1) * g.hq * g.d];
            for group in 0..g.gqa {
                let flat: Vec<f64> = (0..hkv)
                    .flat_map(|head| {
                        let base = (head * g.gqa + group) * g.d;
                        row_q[base..base + g.d].iter().copied()
                    })
                    .collect();
                let mut donor_out = vec![0.0; span];
                let mut shares = Vec::with_capacity(hkv);
                for kv in 0..hkv {
                    let h = kv * g.gqa + group;
                    let raw = &row_q[h * g.d..(h + 1) * g.d];
                    let scores: Vec<f64> = (0..=row)
                        .map(|pos| {
                            let base = pos * span + kv * g.d;
                            if z.donor.contains(&pos) {
                                let mut sum = 0.0;
                                for (i, x) in flat.iter().enumerate() {
                                    let mixed: f64 = (0..g.d)
                                        .map(|dd| {
                                            a.m_k[(kv * g.d + dd) * span + i] * k_donor[base + dd]
                                        })
                                        .sum();
                                    sum += x * mixed;
                                }
                                sum * g.scale
                            } else {
                                raw.iter()
                                    .zip(&k_own[base..base + g.d])
                                    .map(|(a, b)| a * b)
                                    .sum::<f64>()
                                    * g.scale
                            }
                        })
                        .collect();
                    let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let mut total = 0.0;
                    let mut donor_weight = 0.0;
                    let mut own_sum = vec![0.0; g.d];
                    let mut donor_sum = vec![0.0; g.d];
                    for (pos, s) in scores.iter().enumerate() {
                        let w = (s - top).exp();
                        total += w;
                        if z.donor.contains(&pos) {
                            donor_weight += w;
                            for (i, v) in donor_sum.iter_mut().enumerate() {
                                *v += w * v_donor[pos * span + kv * g.d + i];
                            }
                        } else {
                            for (i, v) in own_sum.iter_mut().enumerate() {
                                *v += w * v_own[pos * span + kv * g.d + i];
                            }
                        }
                    }
                    if donor_weight > 0.0 {
                        for (i, v) in donor_sum.iter().enumerate() {
                            donor_out[kv * g.d + i] = v / donor_weight;
                        }
                    }
                    shares.push((donor_weight, own_sum, total));
                }
                for (kv, (donor_weight, own_sum, total)) in shares.iter().enumerate() {
                    let mapped = if *donor_weight > 0.0 {
                        block(&donor_out, &a.m_v, kv, g.d)
                    } else {
                        vec![0.0; g.d]
                    };
                    let base = (row * g.hq + kv * g.gqa + group) * g.d;
                    for dd in 0..g.d {
                        out[base + dd] = (mapped[dd] * donor_weight + own_sum[dd]) / total;
                    }
                }
            }
        }
        out
    }

    /// Deterministic values in `[-1, 0)` for a fixture of `len` values.
    pub(crate) fn fixture(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as f64 / (1u64 << 31) as f64 - 1.0
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::reference::{
        Adapter, Geometry, dense_union_adapted_f64, dense_union_f64, fixture, sliding_1c_f64,
    };
    use super::rule::{Zones, zones};
    use crate::family::kv_ring::KvRing;

    const WINDOW: usize = 4;
    const SINK: usize = 2;

    fn sorted_union(z: &Zones) -> Vec<usize> {
        let mut all: Vec<usize> = z.own.iter().chain(z.donor.iter()).copied().collect();
        all.sort_unstable();
        all
    }

    // Row 9 of a window of 4 and 2 sinks: own 0, 1, 6..=9, donor 2..=5.
    #[test]
    fn the_two_zones_cover_the_prefix_once() {
        for row in 0..16 {
            let z = zones(row, WINDOW, SINK);
            assert_eq!(sorted_union(&z), (0..=row).collect::<Vec<_>>(), "row {row}");
            assert!(z.own.windows(2).all(|w| w[0] < w[1]), "row {row}");
            assert!(z.donor.windows(2).all(|w| w[0] < w[1]), "row {row}");
            assert!(z.own.iter().all(|p| !z.donor.contains(p)), "row {row}");
        }
    }

    #[test]
    fn the_own_zone_is_the_window_plus_the_sinks() {
        assert_eq!(zones(9, WINDOW, SINK).own, vec![0, 1, 6, 7, 8, 9]);
        assert_eq!(zones(4, WINDOW, SINK).own, vec![0, 1, 2, 3, 4]);
        // The window covers the sinks, so the own zone is the whole prefix.
        assert_eq!(zones(2, WINDOW, SINK).own, vec![0, 1, 2]);
    }

    #[test]
    fn the_donor_zone_starts_at_the_sinks_and_ends_one_window_back() {
        assert!(zones(5, WINDOW, SINK).donor.is_empty());
        assert_eq!(zones(6, WINDOW, SINK).donor, vec![2]);
        assert_eq!(zones(7, WINDOW, SINK).donor, vec![2, 3]);
        assert_eq!(zones(9, WINDOW, SINK).donor, vec![2, 3, 4, 5]);
    }

    // The release geometry: chunk 2048, sinks 1024. The donor zone opens at row 3072.
    #[test]
    fn the_release_geometry_opens_the_donor_zone_at_window_plus_sink() {
        assert!(zones(3071, 2048, 1024).donor.is_empty());
        assert_eq!(zones(3072, 2048, 1024).donor, vec![1024]);
        assert_eq!(zones(3072, 2048, 1024).own.len(), 1024 + 2048);
    }

    // Chunk-major execution in layer order: a consumer before the donor reads donor rows of
    // earlier chunks only, for every chunk of at most `window` rows.
    #[test]
    fn every_donor_row_predates_the_chunk_that_asks_for_it() {
        for chunk_rows in 1..=WINDOW {
            for chunk in 0..5 {
                let first_row = chunk * chunk_rows;
                for row in first_row..first_row + chunk_rows {
                    let z = zones(row, WINDOW, SINK);
                    assert!(
                        z.donor.iter().all(|p| *p < first_row),
                        "row {row} of a chunk of {chunk_rows}"
                    );
                }
            }
        }
    }

    fn geometry() -> Geometry {
        Geometry {
            rows: 14,
            hq: 4,
            d: 4,
            gqa: 2,
            scale: 0.5,
            window: WINDOW,
            sink: SINK,
        }
    }

    // One head, one value per row, window 2, sink 1. Row 3 reads own rows 0, 2, 3 with K 1, 3, 4
    // and V 10, 30, 60, and donor row 1 with K 5 and V 50. The union softmax has scores 1..5.
    #[test]
    fn a_hand_computed_row_matches_the_two_zones() {
        let g = Geometry {
            rows: 4,
            hq: 1,
            d: 1,
            gqa: 1,
            scale: 1.0,
            window: 2,
            sink: 1,
        };
        let out = sliding_1c_f64(
            &[1.0, 1.0, 1.0, 1.0],
            &[1.0, 2.0, 3.0, 4.0],
            &[10.0, 20.0, 30.0, 60.0],
            &[4.0, 5.0, 6.0, 7.0],
            &[40.0, 50.0, 60.0, 70.0],
            &g,
            None,
        );
        let w = [(-4.0f64).exp(), (-2.0f64).exp(), (-1.0f64).exp(), 1.0];
        let want = (w[0] * 10.0 + w[1] * 30.0 + w[2] * 60.0 + w[3] * 50.0) / w.iter().sum::<f64>();
        assert!((out[3] - want).abs() <= 1e-12, "row 3 gave {}", out[3]);
        assert_eq!(out[0], 10.0);
    }

    #[test]
    fn the_two_zones_match_the_dense_union() {
        let g = geometry();
        let span = g.hkv() * g.d;
        let q = fixture(g.rows * g.hq * g.d, 1);
        let k_own = fixture(g.rows * span, 2);
        let v_own = fixture(g.rows * span, 3);
        let k_donor = fixture(g.rows * span, 4);
        let v_donor = fixture(g.rows * span, 5);
        let two = sliding_1c_f64(&q, &k_own, &v_own, &k_donor, &v_donor, &g, None);
        let dense = dense_union_f64(&q, &k_own, &v_own, &k_donor, &v_donor, &g);
        let worst = two
            .iter()
            .zip(&dense)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(worst <= 1e-12, "worst {worst}");
    }

    // The own window lives in a sliding ring whose cell is `position % cells`. The sinks stay
    // pinned beside it, so the ring part of the own zone is its window part.
    #[test]
    fn the_ring_holds_the_own_window_and_wraps_without_changing_a_byte() {
        let g = geometry();
        let span = g.hkv() * g.d;
        let ring = KvRing::sliding(g.window, g.window);
        let cells = ring.cells(g.rows);
        assert!(ring.is_ring(g.rows));
        let k_own = fixture(g.rows * span, 2);
        let v_own = fixture(g.rows * span, 3);
        let mut k_ring = vec![0.0; cells * span];
        let mut v_ring = vec![0.0; cells * span];
        let mut wrapped = false;
        for row in 0..g.rows {
            let written = row % cells;
            k_ring[written * span..(written + 1) * span]
                .copy_from_slice(&k_own[row * span..(row + 1) * span]);
            v_ring[written * span..(written + 1) * span]
                .copy_from_slice(&v_own[row * span..(row + 1) * span]);
            let fed = row + 1;
            let kept = ring.kept(fed);
            let window_part: Vec<usize> = zones(row, g.window, g.sink)
                .own
                .into_iter()
                .filter(|p| *p >= g.sink)
                .collect();
            let held: Vec<usize> = kept.clone().filter(|p| *p >= g.sink).collect();
            assert_eq!(held, window_part, "row {row}");
            let runs = ring.runs(g.rows, fed);
            wrapped |= runs.len() > 1;
            let mut gathered_k = Vec::with_capacity(kept.len() * span);
            let mut gathered_v = Vec::with_capacity(kept.len() * span);
            for run in runs {
                for n in 0..run.rows {
                    let cell = (run.cell + n) % cells;
                    gathered_k.extend_from_slice(&k_ring[cell * span..(cell + 1) * span]);
                    gathered_v.extend_from_slice(&v_ring[cell * span..(cell + 1) * span]);
                }
            }
            assert_eq!(
                gathered_k,
                k_own[kept.start * span..fed * span],
                "row {row}"
            );
            assert_eq!(
                gathered_v,
                v_own[kept.start * span..fed * span],
                "row {row}"
            );
        }
        assert!(wrapped, "the fixture never wrapped the ring");
    }

    // Two K/V heads, one query head each, two values per head, rank 1. The maps are the identity,
    // so head 1 keeps its values [3, 4]. It reads its own residual weights. The output residual
    // reads its own donor output [0.5, 1.0], not the group output [1, 2, 3, 4].
    #[test]
    fn each_head_reads_its_own_residual_weights() {
        let eye = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let a = Adapter {
            hkv: 2,
            gqa: 1,
            d: 2,
            rank: 1,
            m_k: eye.clone(),
            m_v: eye,
            dynq_w1: vec![0.5, 0.0, 0.25, 0.0],
            dynq_w3: vec![0.0, 0.5, 0.0, 0.25],
            dynq_w2: vec![1.0, -1.0, 1.0, -1.0],
            dyno_w1: vec![1.0, 0.0, 1.0, 0.0],
            dyno_wq: vec![0.0, 1.0, 0.0, 1.0],
            dyno_w2: vec![1.0, 1.0, 1.0, 1.0],
        };
        let row = [1.0, 2.0, 3.0, 4.0];
        let n = 1.0 / (12.5f64 + 1e-6).sqrt();
        let h1 = 0.75 * n;
        let s = h1 / (1.0 + (-h1).exp()) * n;
        let past = a.project_query(&row, 1);
        assert!((past[0] - (3.0 + s)).abs() <= 1e-12, "past {}", past[0]);
        assert!((past[1] - (4.0 - s)).abs() <= 1e-12, "past {}", past[1]);
        let m = 1.0 / (0.625f64 + 1e-6).sqrt();
        let g1 = 0.5 * m;
        let t = g1 / (1.0 + (-g1).exp()) * (4.0 * n);
        let mapped = a.project_output(&[1.0, 2.0, 3.0, 4.0], &[0.5, 1.0], &row[2..], 1);
        assert!(
            (mapped[0] - (3.0 + t)).abs() <= 1e-12,
            "mapped {}",
            mapped[0]
        );
        assert!(
            (mapped[1] - (4.0 + t)).abs() <= 1e-12,
            "mapped {}",
            mapped[1]
        );
    }

    // One head, two values, rank 1. Q = [1, 2] under M_k^T with M_k = [[1, 2], [3, 4]] gives
    // [5, 11]. O = [3, 4] under M_v = 2 I gives [6, 8]. The residual adds the gated low-rank term.
    #[test]
    fn the_projection_matches_a_hand_computed_adapter() {
        let a = Adapter {
            hkv: 1,
            gqa: 1,
            d: 2,
            rank: 1,
            m_k: vec![1.0, 2.0, 3.0, 4.0],
            m_v: vec![2.0, 0.0, 0.0, 2.0],
            dynq_w1: vec![0.5, 0.0],
            dynq_w3: vec![0.0, 0.5],
            dynq_w2: vec![1.0, -1.0],
            dyno_w1: vec![1.0, 0.0],
            dyno_wq: vec![0.0, 1.0],
            dyno_w2: vec![1.0, 1.0],
        };
        let q = [1.0, 2.0];
        let n = 1.0 / (2.5f64 + 1e-6).sqrt();
        let h1 = 0.5 * n;
        let s = h1 / (1.0 + (-h1).exp()) * n;
        let past = a.project_query(&q, 0);
        assert!((past[0] - (5.0 + s)).abs() <= 1e-12, "past {}", past[0]);
        assert!((past[1] - (11.0 - s)).abs() <= 1e-12, "past {}", past[1]);
        let m = 1.0 / (12.5f64 + 1e-6).sqrt();
        let g1 = 3.0 * m;
        let t = g1 / (1.0 + (-g1).exp()) * (2.0 * n);
        let mapped = a.project_output(&[3.0, 4.0], &[3.0, 4.0], &q, 0);
        assert!(
            (mapped[0] - (6.0 + t)).abs() <= 1e-12,
            "mapped {}",
            mapped[0]
        );
        assert!(
            (mapped[1] - (8.0 + t)).abs() <= 1e-12,
            "mapped {}",
            mapped[1]
        );
    }

    // Identity maps, plus a gated residual of the given rank.
    fn identity_adapter(g: &Geometry, rank: usize, seed: u64) -> Adapter {
        let n = g.hkv() * g.d;
        let mut eye = vec![0.0; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        let mut a = Adapter::linear(g.hkv(), g.gqa, g.d, eye.clone(), eye);
        let hq = g.hq;
        a.rank = rank;
        a.dynq_w1 = fixture(hq * g.d * rank, seed);
        a.dynq_w3 = fixture(hq * g.d * rank, seed + 1);
        a.dynq_w2 = fixture(hq * rank * g.d, seed + 2);
        a.dyno_w1 = fixture(hq * g.d * rank, seed + 3);
        a.dyno_wq = fixture(hq * g.d * rank, seed + 4);
        a.dyno_w2 = fixture(hq * rank * g.d, seed + 5);
        a
    }

    // The adapter touches the donor zone only. An identity adapter reproduces the plain run row
    // for row. A residual adapter leaves the rows before the donor zone opens unchanged.
    #[test]
    fn an_adapter_changes_only_the_donor_zone() {
        let g = geometry();
        let span = g.hkv() * g.d;
        let q = fixture(g.rows * g.hq * g.d, 1);
        let k_own = fixture(g.rows * span, 2);
        let v_own = fixture(g.rows * span, 3);
        let k_donor = fixture(g.rows * span, 4);
        let v_donor = fixture(g.rows * span, 5);
        let run =
            |a: Option<&Adapter>| sliding_1c_f64(&q, &k_own, &v_own, &k_donor, &v_donor, &g, a);
        let plain = run(None);
        let identity = identity_adapter(&g, 0, 11);
        assert_eq!(run(Some(&identity)), plain);
        let residual = identity_adapter(&g, 2, 11);
        let adapted = run(Some(&residual));
        let row_span = g.hq * g.d;
        let opened = (g.window + g.sink) * row_span;
        assert_eq!(adapted[..opened], plain[..opened]);
        for row in g.window + g.sink..g.rows {
            let range = row * row_span..(row + 1) * row_span;
            assert!(
                adapted[range.clone()]
                    .iter()
                    .zip(&plain[range])
                    .any(|(a, b)| a != b),
                "row {row} kept its values although it has a donor zone"
            );
        }
    }

    // A linear adapter: the two-zone path equals the dense union that scores the donor rows with
    // the bilinear form and maps the donor zone's weighted output.
    #[test]
    fn a_linear_adapter_matches_the_dense_union() {
        let g = geometry();
        let n = g.hkv() * g.d;
        let mut m_k = fixture(n * n, 21);
        let mut m_v = fixture(n * n, 22);
        for i in 0..n {
            m_k[i * n + i] += 1.0;
            m_v[i * n + i] += 1.0;
        }
        let a = Adapter::linear(g.hkv(), g.gqa, g.d, m_k, m_v);
        let span = g.hkv() * g.d;
        let q = fixture(g.rows * g.hq * g.d, 1);
        let k_own = fixture(g.rows * span, 2);
        let v_own = fixture(g.rows * span, 3);
        let k_donor = fixture(g.rows * span, 4);
        let v_donor = fixture(g.rows * span, 5);
        let two = sliding_1c_f64(&q, &k_own, &v_own, &k_donor, &v_donor, &g, Some(&a));
        let dense = dense_union_adapted_f64(&q, &k_own, &v_own, &k_donor, &v_donor, &g, &a);
        let worst = two
            .iter()
            .zip(&dense)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(worst <= 1e-12, "worst {worst}");
    }

    // Two K/V heads, two query heads each, one value per head. The maps mix the K/V heads of one
    // query group. M_k^T sends [1, 100] to [201, 403] and M_v sends it to [301, 402].
    #[test]
    fn a_cross_head_map_mixes_the_k_v_heads_of_one_group() {
        let a = Adapter::linear(2, 2, 1, vec![1.0, 2.0, 3.0, 4.0], vec![1.0, 2.0, 3.0, 4.0]);
        // heads: (kv 0, group 0) (kv 0, group 1) (kv 1, group 0) (kv 1, group 1)
        let row = [1.0, 10.0, 100.0, 1000.0];
        assert_eq!(a.project_query(&row, 0), vec![201.0]);
        assert_eq!(a.project_query(&row, 1), vec![2010.0]);
        assert_eq!(a.project_query(&row, 2), vec![403.0]);
        assert_eq!(a.project_query(&row, 3), vec![4030.0]);
        // outputs: M_v without a transpose, over the group [1, 100]
        let group_out = [1.0, 100.0];
        assert_eq!(a.project_output(&group_out, &[1.0], &[0.0], 0), vec![301.0]);
        assert_eq!(
            a.project_output(&group_out, &[100.0], &[0.0], 2),
            vec![402.0]
        );
    }
}
