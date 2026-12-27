//! Code-domain linear-attention reader for fitted KVQ [`DerivedPage`]s (any bit allocation
//! `0..=8` per component, including `K2V1`).
//!
//! Exploits linearity of the inverse transform on `V`:
//!
//! `sum_r p_r * x_r[i] = (sum_r p_r) * mu_v[i] + sum_c ((u_acc[c] + off_v[c] * pg_sum) * aux_v[c]) * inv8_v[c, i]`
//!
//! where `u_acc[c] = sum_r (p_r * gain_r) * u_v[r, c]` and `off_v[c] = 0.5 - 2^(b_v[c] - 1)`. This
//! eliminates per-row `D x D` inverse transforms (`8192/33 = 248.2424x` fewer V-transform MACs at
//! `D=256, R=8192`) while reading strictly `(packed_rows, inv8, aux)`. The reader matches the CUDA
//! code-domain kernel contract bit-for-bit in algebra and keeps `FIFI_KVQ_DERIVED_STATE`
//! independent of any full-precision `Table` copy.

use super::{AttentionPartial, Partitions, Query, bad, dot, page_pair_ends};
use crate::EngError;
use crate::family::step::derived_state::DerivedPage;
use half::f16;

/// Precomputed bit offsets (`off[c]`) and integer bit widths (`bits[c]`) for packed-order
/// components `0..n`, plus centered offset-binary shifts `0.5 - 2^(b - 1)`.
struct PackedLayout {
    active: usize,
    bits: Vec<u8>,
    bit_offsets: Vec<u16>,
    center_offsets: Vec<f64>,
}

impl PackedLayout {
    fn from_aux_bits(aux_bits: &[f32]) -> Result<Self, EngError> {
        let n = aux_bits.len();
        let mut bits = Vec::with_capacity(n);
        let mut bit_offsets = Vec::with_capacity(n);
        let mut center_offsets = Vec::with_capacity(n);
        let mut cursor = 0usize;
        let mut active = 0usize;
        let mut seen_zero = false;
        for (c, &bf) in aux_bits.iter().enumerate() {
            if !bf.is_finite() || bf < 0.0 || bf > 8.0 || bf.fract() != 0.0 {
                return Err(bad("invalid bit width in derived page aux table"));
            }
            let b = bf as u8;
            if b == 0 {
                seen_zero = true;
            } else {
                if seen_zero {
                    return Err(bad("derived page bit widths must be non-increasing"));
                }
                active = c + 1;
            }
            if cursor > usize::from(u16::MAX) {
                return Err(bad("packed row bit offset overflow"));
            }
            bits.push(b);
            bit_offsets.push(cursor as u16);
            center_offsets.push(if b == 0 {
                0.0
            } else {
                0.5 - f64::from(1u32 << (b - 1))
            });
            cursor += usize::from(b);
        }
        Ok(Self {
            active,
            bits,
            bit_offsets,
            center_offsets,
        })
    }

    #[inline]
    fn read_code(&self, row: &[u32], c: usize) -> u32 {
        let b = usize::from(self.bits[c]);
        let o = usize::from(self.bit_offsets[c]);
        let word_idx = o >> 5;
        let shift = o & 31;
        let mut u = row[word_idx] >> shift;
        if shift + b > 32 {
            u |= row[word_idx + 1] << (32 - shift);
        }
        u & ((1u32 << b) - 1)
    }

    // Minimum packed words required to store all active bit planes.
    fn min_code_words(&self) -> usize {
        self.active
            .checked_sub(1)
            .map_or(0, |last| {
                usize::from(self.bit_offsets[last]) + usize::from(self.bits[last])
            })
            .div_ceil(32)
    }

    // Computes one packed key row's code-domain dot product against `w_k`.
    fn score_k_row(&self, k_row: &[u32], w_k: &[f64], q_bias: f64, all_b2: bool) -> f64 {
        let mut score = q_bias;
        if all_b2 {
            for (c, &wc) in w_k.iter().enumerate() {
                let u = (k_row[c >> 4] >> ((c & 15) * 2)) & 3;
                score += f64::from(u) * wc;
            }
        } else {
            for (c, &wc) in w_k.iter().enumerate() {
                let u = self.read_code(k_row, c);
                score += f64::from(u) * wc;
            }
        }
        score
    }

    // Accumulates one packed value row's weighted codes into `u_acc`.
    fn accum_v_row(&self, v_row: &[u32], pg: f64, u_acc: &mut [f64], all_b1: bool) {
        if all_b1 {
            for (c, acc) in u_acc.iter_mut().enumerate() {
                if ((v_row[c >> 5] >> (c & 31)) & 1) != 0 {
                    *acc += pg;
                }
            }
        } else {
            for (c, acc) in u_acc.iter_mut().enumerate() {
                let u = self.read_code(v_row, c);
                *acc += pg * f64::from(u);
            }
        }
    }
}

// Borrowed raw slices describing one fitted `(K, V)` derived page pair.
struct RawDerivedPage<'a> {
    k_packed: &'a [u32],
    k_row_words: usize,
    k_inv8: &'a [i8],
    k_aux: &'a [f32],
    v_packed: &'a [u32],
    v_row_words: usize,
    v_inv8: &'a [i8],
    v_aux: &'a [f32],
    rows: usize,
    first_row: u64,
}

// Query vector projected once per page into the key code domain.
struct KeyProjection {
    w_k: Vec<f64>,
    q_bias: f64,
}

// Running online-softmax and code-domain value accumulators across a page.
struct CodeDomainAccum {
    max_logit: f64,
    sum_exp: f64,
    pg_sum: f64,
    u_acc: Vec<f64>,
}

impl<'a> RawDerivedPage<'a> {
    fn validate_slices(&self, n: usize) -> Result<(), EngError> {
        if n == 0
            || self.k_inv8.len() != n * n
            || self.v_inv8.len() != n * n
            || self.k_aux.len() != 3 * n
            || self.v_aux.len() != 3 * n
            || self.k_row_words == 0
            || self.v_row_words < 2
            || self.k_packed.len() < self.rows.saturating_mul(self.k_row_words)
            || self.v_packed.len() < self.rows.saturating_mul(self.v_row_words)
        {
            return Err(bad("invalid raw derived page slice lengths"));
        }
        Ok(())
    }

    // Phase 0: transform query into key code domain once per page (`O(D^2)` amortized over `R`).
    fn project_key_query(
        &self,
        query: &Query<'_>,
        k_layout: &PackedLayout,
    ) -> Result<KeyProjection, EngError> {
        let n = query.vector.len();
        let mut w_k = vec![0.0f64; k_layout.active];
        let mut q_bias = dot(query.vector, &self.k_aux[n..2 * n]);
        for (c, w_k_slot) in w_k.iter_mut().enumerate() {
            let mut w = 0.0f64;
            for i in 0..n {
                w += f64::from(self.k_inv8[i * n + c]) * f64::from(query.vector[i]);
            }
            let wc = w * f64::from(self.k_aux[c]);
            if !wc.is_finite() {
                return Err(bad("non-finite key code-domain projection"));
            }
            *w_k_slot = wc;
            q_bias += k_layout.center_offsets[c] * wc;
        }
        if !q_bias.is_finite() {
            return Err(bad("non-finite key bias term"));
        }
        Ok(KeyProjection { w_k, q_bias })
    }

    // Phase 1: stream K/V packed rows with online softmax, accumulating V strictly in code domain.
    fn accumulate_rows(
        &self,
        k_layout: &PackedLayout,
        v_layout: &PackedLayout,
        k_proj: &KeyProjection,
        query: &Query<'_>,
        resident: &[u64],
    ) -> Result<CodeDomainAccum, EngError> {
        let k_all_b2 = k_layout.bits[..k_layout.active].iter().all(|&b| b == 2);
        let v_all_b1 = v_layout.bits[..v_layout.active].iter().all(|&b| b == 1);
        let v_gain_word = self.v_row_words - 1;
        let mut accum = CodeDomainAccum {
            max_logit: f64::NEG_INFINITY,
            sum_exp: 0.0f64,
            pg_sum: 0.0f64,
            u_acc: vec![0.0f64; v_layout.active],
        };
        for r in 0..self.rows {
            let at = self.first_row + r as u64;
            if resident.binary_search(&at).is_ok() {
                continue;
            }
            let k_row = &self.k_packed[r * self.k_row_words..(r + 1) * self.k_row_words];
            let score = k_layout.score_k_row(k_row, &k_proj.w_k, k_proj.q_bias, k_all_b2);
            let logit = query.scale * score + query.bias.at(query.position - at);
            if !logit.is_finite() {
                return Err(bad("non-finite attention logit in linear derived reader"));
            }
            let v_row = &self.v_packed[r * self.v_row_words..(r + 1) * self.v_row_words];
            let gain = f64::from(f16::from_bits(v_row[v_gain_word] as u16).to_f32());
            if !gain.is_finite() {
                return Err(bad("non-finite V gain in linear derived reader"));
            }
            let p = accum.advance_softmax(logit);
            let pg = p * gain;
            accum.pg_sum += pg;
            v_layout.accum_v_row(v_row, pg, &mut accum.u_acc, v_all_b1);
        }
        Ok(accum)
    }
}

impl CodeDomainAccum {
    // Updates the running online-softmax maximum, rescales prior totals, and returns weight `p`.
    fn advance_softmax(&mut self, logit: f64) -> f64 {
        let p = if logit > self.max_logit {
            let alpha = if self.max_logit == f64::NEG_INFINITY {
                0.0
            } else {
                (self.max_logit - logit).exp()
            };
            self.sum_exp *= alpha;
            self.pg_sum *= alpha;
            for acc in &mut self.u_acc {
                *acc *= alpha;
            }
            self.max_logit = logit;
            1.0
        } else {
            (logit - self.max_logit).exp()
        };
        self.sum_exp += p;
        p
    }

    // Phase 2: single inverse V transform over accumulated code-domain vector (`O(D^2)` once/page).
    fn finish_partial(
        &self,
        n: usize,
        v_layout: &PackedLayout,
        v_inv8: &[i8],
        v_aux: &[f32],
    ) -> Result<AttentionPartial, EngError> {
        let mut out = AttentionPartial::new(n)?;
        if self.sum_exp == 0.0 {
            return Ok(out);
        }
        let mut shifted = vec![0.0f64; v_layout.active];
        for c in 0..v_layout.active {
            shifted[c] =
                (self.u_acc[c] + v_layout.center_offsets[c] * self.pg_sum) * f64::from(v_aux[c]);
        }
        let mut v_weighted = vec![0.0f64; n];
        for i in 0..n {
            v_weighted[i] = self.sum_exp * f64::from(v_aux[n + i]);
        }
        for (c, &sc) in shifted.iter().enumerate() {
            let row = &v_inv8[c * n..(c + 1) * n];
            for i in 0..n {
                v_weighted[i] += sc * f64::from(row[i]);
            }
        }
        let v_norm: Vec<f64> = v_weighted.iter().map(|&v| v / self.sum_exp).collect();
        // AttentionPartial stores (m, l, acc/l): pushing `v_weighted / sum_exp` once at
        // `max_logit + ln(sum_exp)` preserves `exp(m - M) * l = exp(max_logit - M) * sum_exp` in merge.
        let log_sum = if self.sum_exp == 1.0 {
            self.max_logit
        } else {
            self.max_logit + self.sum_exp.ln()
        };
        out.push(log_sum, &v_norm)?;
        Ok(out)
    }
}

/// Evaluates one fitted `(K, V)` page strictly from `(packed_rows, inv8, aux)` into an
/// unnormalized online-softmax [`AttentionPartial`] using the `V`-transform linearity identity.
///
/// Requires `k_row_words >= 1` and `v_row_words >= 2` (all-zero-bit allocations carry one padding
/// word so device slices remain non-empty).
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_page_partial_raw(
    k_packed: &[u32],
    k_row_words: usize,
    k_inv8: &[i8],
    k_aux: &[f32],
    v_packed: &[u32],
    v_row_words: usize,
    v_inv8: &[i8],
    v_aux: &[f32],
    rows: usize,
    first_row: u64,
    query: &Query<'_>,
    resident: &[u64],
) -> Result<AttentionPartial, EngError> {
    let page = RawDerivedPage {
        k_packed,
        k_row_words,
        k_inv8,
        k_aux,
        v_packed,
        v_row_words,
        v_inv8,
        v_aux,
        rows,
        first_row,
    };
    let n = query.vector.len();
    page.validate_slices(n)?;
    let k_layout = PackedLayout::from_aux_bits(&page.k_aux[2 * n..3 * n])?;
    let v_layout = PackedLayout::from_aux_bits(&page.v_aux[2 * n..3 * n])?;
    let k_need_words = k_layout.min_code_words();
    let v_need_words = v_layout.min_code_words() + 1;
    if page.k_row_words < k_need_words || page.v_row_words < v_need_words {
        return Err(bad("packed row words shorter than active bit width"));
    }
    let k_proj = page.project_key_query(query, &k_layout)?;
    let accum = page.accumulate_rows(&k_layout, &v_layout, &k_proj, query, resident)?;
    accum.finish_partial(n, &v_layout, page.v_inv8, page.v_aux)
}

/// Evaluates one fitted `(K, V)` [`DerivedPage`] pair using the `V`-transform linearity path.
pub(crate) fn linear_page_partial(
    key: &DerivedPage,
    value: &DerivedPage,
    query: &Query<'_>,
    resident: &[u64],
) -> Result<AttentionPartial, EngError> {
    page_pair_ends(key, value, query.vector.len())?;
    let ki = key.inputs();
    let (k_inv8, k_aux) = key.table_words();
    let (v_inv8, v_aux) = value.table_words();
    linear_page_partial_raw(
        key.packed_rows(),
        key.row_words(),
        k_inv8,
        k_aux,
        value.packed_rows(),
        value.row_words(),
        v_inv8,
        v_aux,
        ki.key.rows,
        ki.key.first_row,
        query,
        resident,
    )
}

/// Fast code-domain linear sibling of [`super::attend_kernel`]: uses `inv8` on both `K` and `V`
/// and applies `V`'s inverse transform once per page rather than once per row.
pub(crate) fn attend_linear<E>(
    query: &Query<'_>,
    sink: f64,
    partitions: Partitions<'_, E>,
) -> Result<Vec<f64>, EngError>
where
    E: Fn(u64) -> Result<(Vec<f32>, Vec<f32>), EngError>,
{
    let width = query.vector.len();
    if partitions.resident.windows(2).any(|w| w[0] >= w[1]) {
        return Err(bad("the resident rows are sorted, without repeats"));
    }
    let (mut coarse, mut precise) = (AttentionPartial::new(width)?, AttentionPartial::new(width)?);
    for &(key, value) in partitions.pages {
        let end = page_pair_ends(key, value, width)?;
        if end > query.position + 1 {
            return Err(bad("a fitted page reaches ahead of the query"));
        }
        if partitions.tail.start < end {
            return Err(bad("a fitted page overlaps the recent tail"));
        }
        let page = linear_page_partial(key, value, query, partitions.resident)?;
        coarse.merge(&page)?;
    }
    let push_exact = |part: &mut AttentionPartial, at: u64| -> Result<(), EngError> {
        let (key, value) = (partitions.exact)(at)?;
        if key.len() != width || value.len() != width {
            return Err(bad("an exact row does not match the query width"));
        }
        let distance = query
            .position
            .checked_sub(at)
            .ok_or_else(|| bad("an exact row lies ahead of the query"))?;
        let value: Vec<f64> = value.iter().map(|v| f64::from(*v)).collect();
        part.push(
            query.scale * dot(query.vector, &key) + query.bias.at(distance),
            &value,
        )
    };
    for &at in partitions.resident {
        push_exact(&mut precise, at)?;
    }
    for at in partitions.tail.clone() {
        if partitions.resident.binary_search(&at).is_err() {
            push_exact(&mut precise, at)?;
        }
    }
    precise.merge(&coarse)?;
    precise.finish(sink)
}

#[cfg(test)]
use super::Bias;
#[cfg(test)]
use crate::family::kvq_codec;
#[cfg(test)]
use crate::family::step::derived_state::Plane;

/// Independent oracle decoding `V` explicitly via `inv8_v` (no linearity optimization) to verify
/// `linear_page_partial` to machine precision.
#[cfg(test)]
fn oracle_inv8_v_page(
    key: &DerivedPage,
    value: &DerivedPage,
    query: &Query<'_>,
    resident: &[u64],
) -> Result<AttentionPartial, EngError> {
    let n = query.vector.len();
    let (k_inv8, k_aux) = key.table_words();
    let (v_inv8, v_aux) = value.table_words();
    let k_perm = kvq_codec::pack_perm(key.table());
    let v_perm = kvq_codec::pack_perm(value.table());
    let (mut codes, mut gain) = (vec![0i8; n], vec![0.0f32; 1]);
    let mut out = AttentionPartial::new(n)?;
    for r in 0..key.inputs().key.rows {
        let at = key.inputs().key.first_row + r as u64;
        if resident.binary_search(&at).is_ok() {
            continue;
        }
        let kw = key.row_words();
        kvq_codec::unpack_rows(
            key.table(),
            &key.packed_rows()[r * kw..(r + 1) * kw],
            &mut codes,
            &mut [],
        );
        let mut score = dot(query.vector, &k_aux[n..2 * n]);
        for (c, &pc) in k_perm.iter().enumerate() {
            if k_aux[2 * n + c] != 0.0 {
                let w: f64 = (0..n)
                    .map(|i| f64::from(k_inv8[i * n + c]) * f64::from(query.vector[i]))
                    .sum();
                score += (f64::from(codes[pc]) + 0.5) * f64::from(k_aux[c]) * w;
            }
        }
        let vw = value.row_words();
        kvq_codec::unpack_rows(
            value.table(),
            &value.packed_rows()[r * vw..(r + 1) * vw],
            &mut codes,
            &mut gain,
        );
        let mut v_row = vec![0.0f64; n];
        for i in 0..n {
            v_row[i] = f64::from(v_aux[n + i]);
        }
        for (c, &pc) in v_perm.iter().enumerate() {
            if v_aux[2 * n + c] != 0.0 {
                let coeff = (f64::from(codes[pc]) + 0.5) * f64::from(gain[0]) * f64::from(v_aux[c]);
                for i in 0..n {
                    v_row[i] += coeff * f64::from(v_inv8[c * n + i]);
                }
            }
        }
        out.push(
            query.scale * score + query.bias.at(query.position - at),
            &v_row,
        )?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Instant;

    use super::*;
    use crate::family::mem::quota::Quota;
    use crate::family::step::derived_attention::{attend, attend_kernel};
    use crate::family::step::derived_state::{CodecConfig, DerivedStore, PageKey, PlaneView};

    fn synth(count: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..count)
            .map(|_| {
                let mut sum = 0.0;
                for _ in 0..3 {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    sum += (s >> 8) as f32 / 16_777_216.0;
                }
                sum - 1.5
            })
            .collect()
    }

    fn mixed_metric(n: usize, seed: u32) -> Vec<f64> {
        let a = synth(n * n, seed);
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let s: f32 = (0..n).map(|k| a[k * n + i] * a[k * n + j]).sum();
                m[i * n + j] = f64::from(s) / n as f64 + if i == j { 0.5 } else { 0.0 };
            }
        }
        m
    }

    #[test]
    fn linearity_matches_explicit_inv8_oracle_to_machine_precision_and_bounds_f32_table() {
        for (n, rows, seed) in [(128usize, 64usize, 0x101u32), (256, 64, 0x202)] {
            let tenant = [7u8; 32];
            let k_data = synth(rows * n, seed);
            let v_data = synth(rows * n, seed ^ 0x55);
            let mk = mixed_metric(n, seed ^ 0xaa);
            let mv = mixed_metric(n, seed ^ 0xbb);
            let mut store = DerivedStore::new(
                Arc::new(Quota::new(0, 256 << 20)),
                tenant,
                CodecConfig {
                    chunk_rows: rows,
                    ..CodecConfig::k2v1()
                },
            );
            let k_id = store
                .fit(
                    PageKey {
                        tenant,
                        slot: 0,
                        visit: 1,
                        kv_head: 0,
                        plane: Plane::Key,
                        first_row: 0,
                        rows,
                    },
                    PlaneView {
                        floats: &k_data,
                        stride: n,
                        row_width: n,
                    },
                    rows,
                    &mk,
                )
                .expect("fit k");
            let v_id = store
                .fit(
                    PageKey {
                        tenant,
                        slot: 0,
                        visit: 1,
                        kv_head: 0,
                        plane: Plane::Value,
                        first_row: 0,
                        rows,
                    },
                    PlaneView {
                        floats: &v_data,
                        stride: n,
                        row_width: n,
                    },
                    rows,
                    &mv,
                )
                .expect("fit v");
            let k_page = store.get(&k_id).unwrap();
            let v_page = store.get(&v_id).unwrap();
            let q_vec = synth(n, seed ^ 0xcc);
            let q = Query {
                vector: &q_vec,
                scale: 1.0 / (n as f64).sqrt(),
                bias: Bias {
                    table: &[],
                    extent: 0,
                    relative: &[],
                },
                position: rows as u64 + 8,
            };
            let resident = [5u64, 19u64, 41u64];
            let sink = 0.25;

            let got_part = linear_page_partial(k_page, v_page, &q, &resident).expect("linear");
            let ref_part = oracle_inv8_v_page(k_page, v_page, &q, &resident).expect("oracle");
            let got = got_part.finish(sink).expect("got finish");
            let want = ref_part.finish(sink).expect("ref finish");
            let max_exact_diff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_exact_diff < 1e-12,
                "n={n}: linearity diverged from explicit inv8 oracle: max_diff={max_exact_diff}"
            );

            // Compare end-to-end attend_linear against attend_kernel (f32 V table) and attend.
            let tail_start = rows as u64;
            let tail_k = synth(4 * n, seed ^ 0xdd);
            let tail_v = synth(4 * n, seed ^ 0xee);
            let exact = |at: u64| {
                if at < tail_start {
                    let r = at as usize;
                    Ok((
                        k_data[r * n..(r + 1) * n].to_vec(),
                        v_data[r * n..(r + 1) * n].to_vec(),
                    ))
                } else {
                    let r = (at - tail_start) as usize;
                    Ok((
                        tail_k[r * n..(r + 1) * n].to_vec(),
                        tail_v[r * n..(r + 1) * n].to_vec(),
                    ))
                }
            };
            let lin = attend_linear(
                &q,
                sink,
                Partitions {
                    pages: &[(k_page, v_page)],
                    resident: &resident,
                    tail: tail_start..tail_start + 4,
                    exact,
                },
            )
            .expect("attend_linear");
            let kern = attend_kernel(
                &q,
                sink,
                Partitions {
                    pages: &[(k_page, v_page)],
                    resident: &resident,
                    tail: tail_start..tail_start + 4,
                    exact,
                },
            )
            .expect("attend_kernel");
            let full_f32 = attend(
                &q,
                sink,
                Partitions {
                    pages: &[(k_page, v_page)],
                    resident: &resident,
                    tail: tail_start..tail_start + 4,
                    exact,
                },
            )
            .expect("attend");
            let diff_kern = lin
                .iter()
                .zip(&kern)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            let diff_f32 = lin
                .iter()
                .zip(&full_f32)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                diff_kern < 1e-2 && diff_f32 < 2e-2,
                "n={n}: diff_kern={diff_kern} diff_f32={diff_f32}"
            );
        }
    }

    #[test]
    #[ignore = "roofline microbenchmark comparing attend_linear vs attend_kernel on 8192-row K2V1 page"]
    fn bench_derived_k2v1_linear_8192() {
        let (n, rows) = (256usize, 8192usize);
        let tenant = [9u8; 32];
        let k_data = synth(rows * n, 0x303);
        let v_data = synth(rows * n, 0x404);
        let mk = mixed_metric(n, 0x505);
        let mv = mixed_metric(n, 0x606);
        let mut store = DerivedStore::new(
            Arc::new(Quota::new(0, 256 << 20)),
            tenant,
            CodecConfig::k2v1(),
        );
        let k_id = store
            .fit(
                PageKey {
                    tenant,
                    slot: 0,
                    visit: 0,
                    kv_head: 0,
                    plane: Plane::Key,
                    first_row: 0,
                    rows,
                },
                PlaneView {
                    floats: &k_data,
                    stride: n,
                    row_width: n,
                },
                rows,
                &mk,
            )
            .expect("fit k");
        let v_id = store
            .fit(
                PageKey {
                    tenant,
                    slot: 0,
                    visit: 0,
                    kv_head: 0,
                    plane: Plane::Value,
                    first_row: 0,
                    rows,
                },
                PlaneView {
                    floats: &v_data,
                    stride: n,
                    row_width: n,
                },
                rows,
                &mv,
            )
            .expect("fit v");
        let kp = store.get(&k_id).unwrap();
        let vp = store.get(&v_id).unwrap();
        let q_vec = synth(n, 0x707);
        let q = Query {
            vector: &q_vec,
            scale: 1.0 / (n as f64).sqrt(),
            bias: Bias {
                table: &[],
                extent: 0,
                relative: &[],
            },
            position: rows as u64,
        };
        let exact = |_: u64| Ok((vec![0.0f32; n], vec![0.0f32; n]));
        let t0 = Instant::now();
        let out_lin = attend_linear(
            &q,
            0.0,
            Partitions {
                pages: &[(kp, vp)],
                resident: &[],
                tail: rows as u64..rows as u64,
                exact,
            },
        )
        .expect("lin");
        let lin_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let out_kern = attend_kernel(
            &q,
            0.0,
            Partitions {
                pages: &[(kp, vp)],
                resident: &[],
                tail: rows as u64..rows as u64,
                exact,
            },
        )
        .expect("kern");
        let kern_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let max_diff = out_lin
            .iter()
            .zip(&out_kern)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let k_bytes =
            kp.packed_rows().len() * 4 + kp.table_words().0.len() + kp.table_words().1.len() * 4;
        let v_bytes =
            vp.packed_rows().len() * 4 + vp.table_words().0.len() + vp.table_words().1.len() * 4;
        eprintln!(
            "BENCH_K2V1 D={n} R={rows} k_bytes={k_bytes} v_bytes={v_bytes} total_bytes={} lin_ms={lin_ms:.3} kern_ms={kern_ms:.3} speedup={:.2}x max_diff_vs_f32_v={max_diff:.6}",
            k_bytes + v_bytes,
            kern_ms / lin_ms
        );
    }
}
