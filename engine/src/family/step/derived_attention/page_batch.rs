//! Shared backend-neutral packer and validator turning fitted [`DerivedPage`] pairs into
//! contiguous multi-page buffers matching both the CUDA and Metal `derived_k2v1_attn_gqa_pages`
//! device kernel contracts.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "host multi-page packer retained for parity and cross-backend dispatch tests"
    )
)]

use super::super::derived_state::{DerivedPage, PageKey};
use super::{bad, page_pair_ends};
use crate::EngError;

/// Both CUDA and Metal grouped-query multi-page kernels accept `head_dim` in `32..=256`,
/// multiples of `32`, and at most `65,535` pages along grid dimension `z`.
pub(crate) const MIN_HEAD_DIM: usize = 32;
pub(crate) const MAX_HEAD_DIM: usize = 256;
pub(crate) const MAX_PAGES: usize = 65_535;

/// Contiguous host buffers ready for upload to either CUDA or Metal
/// `derived_k2v1_attn_gqa_pages` and `derived_k2v1_merge`.
#[derive(Debug, Clone)]
pub(crate) struct DerivedPageBatch {
    pub(crate) head_dim: usize,
    pub(crate) rows_per_page: usize,
    pub(crate) n_pages: usize,
    pub(crate) k_row_words: usize,
    pub(crate) v_row_words: usize,
    /// True for a batch whose every page pair carries bit-identical `(inv8, aux)` tables for both K
    /// and V, so `k_inv8`/`v_inv8` hold one table instead of `n_pages`.
    pub(crate) table_shared: bool,
    /// True for a batch whose every key page encodes uniform 2-bit codes and whose every value page
    /// encodes uniform 1-bit codes across all `head_dim` components.
    pub(crate) exact_k2v1: bool,
    pub(crate) k_packed: Vec<u32>,
    pub(crate) k_inv8: Vec<i8>,
    pub(crate) k_aux: Vec<f32>,
    pub(crate) v_packed: Vec<u32>,
    pub(crate) v_inv8: Vec<i8>,
    pub(crate) v_aux: Vec<f32>,
}

fn validate_aux_and_words(
    aux: &[f32],
    head_dim: usize,
    row_words: usize,
    is_v: bool,
    expect_bits: u8,
) -> Result<bool, EngError> {
    if aux.len() != 3 * head_dim {
        return Err(bad("derived page aux table length mismatch"));
    }
    if aux[..2 * head_dim].iter().any(|v| !v.is_finite()) {
        return Err(bad("derived page aux table contains non-finite value"));
    }
    let mut bit_sum = 0usize;
    let mut seen_zero = false;
    let mut all_expected = true;
    for &bf in &aux[2 * head_dim..] {
        if !bf.is_finite() || bf < 0.0 || bf > 8.0 || bf.fract() != 0.0 {
            return Err(bad("invalid bit width in derived page aux table"));
        }
        let b = bf as u8;
        if b == 0 {
            seen_zero = true;
        } else if seen_zero {
            return Err(bad("derived page bit widths must be non-increasing"));
        }
        if b != expect_bits {
            all_expected = false;
        }
        bit_sum += usize::from(b);
    }
    let code_words = bit_sum.div_ceil(32);
    let need_words = if is_v {
        code_words.checked_add(1)
    } else {
        Some(code_words)
    }
    .ok_or_else(|| bad("derived page row word count overflow"))?;
    let min_words = if is_v { 2 } else { 1 };
    if row_words < min_words || need_words > row_words {
        return Err(bad("derived page row words do not cover packed bit sum"));
    }
    Ok(all_expected)
}

fn f32_slices_bitwise_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn same_scope(a: &PageKey, b: &PageKey) -> bool {
    (a.tenant, a.slot, a.visit, a.kv_head) == (b.tenant, b.slot, b.visit, b.kv_head)
}

struct BatchHeader<'a> {
    head_dim: usize,
    rows_per_page: usize,
    k_row_words: usize,
    v_row_words: usize,
    inv_len: usize,
    k0_key: &'a PageKey,
    k0_inv8: &'a [i8],
    k0_aux: &'a [f32],
    v0_inv8: &'a [i8],
    v0_aux: &'a [f32],
}

fn validate_page_pair(
    hdr: &BatchHeader<'_>,
    k_page: &DerivedPage,
    v_page: &DerivedPage,
    table_shared: &mut bool,
    exact_k2v1: &mut bool,
) -> Result<(u64, u64), EngError> {
    let end = page_pair_ends(k_page, v_page, hdr.head_dim)?;
    let ki = k_page.inputs();
    let vi = v_page.inputs();
    if ki.key.tenant != vi.key.tenant
        || ki.key.slot != vi.key.slot
        || !same_scope(hdr.k0_key, &ki.key)
    {
        return Err(bad(
            "derived page batch mixes tenants, slots, visits, or KV heads",
        ));
    }
    if ki.key.rows != hdr.rows_per_page
        || k_page.row_words() != hdr.k_row_words
        || v_page.row_words() != hdr.v_row_words
    {
        return Err(bad(
            "derived page batch requires uniform rows and row_words across pages",
        ));
    }
    let k_need = hdr
        .rows_per_page
        .checked_mul(hdr.k_row_words)
        .ok_or_else(|| bad("derived key packed size overflow"))?;
    let v_need = hdr
        .rows_per_page
        .checked_mul(hdr.v_row_words)
        .ok_or_else(|| bad("derived value packed size overflow"))?;
    if k_page.packed_rows().len() != k_need || v_page.packed_rows().len() != v_need {
        return Err(bad("derived page packed buffer length mismatch"));
    }
    let (k_inv8, k_aux) = k_page.table_words();
    let (v_inv8, v_aux) = v_page.table_words();
    if k_inv8.len() != hdr.inv_len || v_inv8.len() != hdr.inv_len {
        return Err(bad("derived page inv8 buffer length mismatch"));
    }
    *exact_k2v1 &= validate_aux_and_words(k_aux, hdr.head_dim, hdr.k_row_words, false, 2)?;
    *exact_k2v1 &= validate_aux_and_words(v_aux, hdr.head_dim, hdr.v_row_words, true, 1)?;
    if *table_shared
        && (k_inv8 != hdr.k0_inv8
            || v_inv8 != hdr.v0_inv8
            || !f32_slices_bitwise_eq(k_aux, hdr.k0_aux)
            || !f32_slices_bitwise_eq(v_aux, hdr.v0_aux))
    {
        *table_shared = false;
    }
    Ok((ki.key.first_row, end))
}

fn check_disjoint_ranges(mut ranges: Vec<(u64, u64)>) -> Result<(), EngError> {
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(bad("derived page batch contains overlapping row ranges"));
        }
    }
    Ok(())
}

fn copy_batch_buffers(
    pages: &[(&DerivedPage, &DerivedPage)],
    hdr: &BatchHeader<'_>,
    table_shared: bool,
    exact_k2v1: bool,
) -> Result<DerivedPageBatch, EngError> {
    let n_pages = pages.len();
    let k_total_words = n_pages
        .checked_mul(hdr.rows_per_page)
        .and_then(|r| r.checked_mul(hdr.k_row_words))
        .ok_or_else(|| bad("derived batch key buffer overflow"))?;
    let v_total_words = n_pages
        .checked_mul(hdr.rows_per_page)
        .and_then(|r| r.checked_mul(hdr.v_row_words))
        .ok_or_else(|| bad("derived batch value buffer overflow"))?;
    let table_pages = if table_shared { 1 } else { n_pages };
    let inv_total = table_pages
        .checked_mul(hdr.inv_len)
        .ok_or_else(|| bad("derived batch inv8 buffer overflow"))?;
    let aux_total = table_pages
        .checked_mul(3 * hdr.head_dim)
        .ok_or_else(|| bad("derived batch aux buffer overflow"))?;

    let mut k_packed = Vec::with_capacity(k_total_words);
    let mut v_packed = Vec::with_capacity(v_total_words);
    let mut k_inv8 = Vec::with_capacity(inv_total);
    let mut v_inv8 = Vec::with_capacity(inv_total);
    let mut k_aux = Vec::with_capacity(aux_total);
    let mut v_aux = Vec::with_capacity(aux_total);

    for (idx, &(k_page, v_page)) in pages.iter().enumerate() {
        k_packed.extend_from_slice(k_page.packed_rows());
        v_packed.extend_from_slice(v_page.packed_rows());
        if !table_shared || idx == 0 {
            let (ki, ka) = k_page.table_words();
            let (vi, va) = v_page.table_words();
            k_inv8.extend_from_slice(ki);
            k_aux.extend_from_slice(ka);
            v_inv8.extend_from_slice(vi);
            v_aux.extend_from_slice(va);
        }
    }

    Ok(DerivedPageBatch {
        head_dim: hdr.head_dim,
        rows_per_page: hdr.rows_per_page,
        n_pages,
        k_row_words: hdr.k_row_words,
        v_row_words: hdr.v_row_words,
        table_shared,
        exact_k2v1,
        k_packed,
        k_inv8,
        k_aux,
        v_packed,
        v_inv8,
        v_aux,
    })
}

impl DerivedPageBatch {
    /// Validates and packs disjoint `(K, V)` page pairs belonging to one
    /// `(tenant, slot, visit, kv_head)` into contiguous multi-page device buffers
    /// preserving the caller's page order.
    pub(crate) fn pack(pages: &[(&DerivedPage, &DerivedPage)]) -> Result<Self, EngError> {
        let n_pages = pages.len();
        if n_pages == 0 {
            return Err(bad("derived page batch must not be empty"));
        }
        if n_pages > MAX_PAGES {
            return Err(bad("derived page batch exceeds MAX_PAGES"));
        }

        let (k0, v0) = pages[0];
        let k0_in = k0.inputs();
        let head_dim = k0_in.row_width;
        if !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&head_dim) || !head_dim.is_multiple_of(32) {
            return Err(bad(
                "derived page batch head_dim must be a multiple of 32 in 32..=256",
            ));
        }
        let rows_per_page = k0_in.key.rows;
        if rows_per_page == 0 {
            return Err(bad("derived page batch rows_per_page must be positive"));
        }
        let (k0_inv8, k0_aux) = k0.table_words();
        let (v0_inv8, v0_aux) = v0.table_words();
        let inv_len = head_dim
            .checked_mul(head_dim)
            .ok_or_else(|| bad("derived page inv8 size overflow"))?;
        let hdr = BatchHeader {
            head_dim,
            rows_per_page,
            k_row_words: k0.row_words(),
            v_row_words: v0.row_words(),
            inv_len,
            k0_key: &k0_in.key,
            k0_inv8,
            k0_aux,
            v0_inv8,
            v0_aux,
        };

        let mut ranges = Vec::with_capacity(n_pages);
        let mut table_shared = true;
        let mut exact_k2v1 = true;
        for &(k_page, v_page) in pages {
            ranges.push(validate_page_pair(
                &hdr,
                k_page,
                v_page,
                &mut table_shared,
                &mut exact_k2v1,
            )?);
        }

        check_disjoint_ranges(ranges)?;
        copy_batch_buffers(pages, &hdr, table_shared, exact_k2v1)
    }

    pub(crate) fn table_pages(&self) -> usize {
        if self.table_shared { 1 } else { self.n_pages }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::family::mem::quota::Quota;
    use crate::family::step::derived_state::{CodecConfig, DerivedStore, Plane, PlaneView};

    fn identity(n: usize) -> Vec<f64> {
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            m[i * n + i] = 1.0;
        }
        m
    }

    fn synth_rows(rows: usize, dim: usize, seed: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * dim);
        for r in 0..rows {
            for d in 0..dim {
                let x = ((r as f32 + 1.0) * 0.13 + (d as f32 + 1.0) * 0.07 + seed).sin();
                let y = ((r as f32 * 0.03) - (d as f32 * 0.05) + seed * 0.5).cos();
                out.push(x + 0.25 * y);
            }
        }
        out
    }

    struct FitSpec {
        tenant: [u8; 32],
        slot: usize,
        visit: usize,
        kv_head: usize,
        first_row: u64,
        rows: usize,
        dim: usize,
    }

    fn fit_pair_at(
        store: &mut DerivedStore,
        spec: FitSpec,
        seed: f32,
    ) -> (
        crate::family::step::derived_state::DerivedIdentity,
        crate::family::step::derived_state::DerivedIdentity,
    ) {
        let total = spec.first_row as usize + spec.rows;
        let stride = (spec.kv_head + 1) * spec.dim;
        let k_data = synth_rows(total, stride, seed);
        let v_data = synth_rows(total, stride, seed + 1.7);
        let metric = identity(spec.dim);
        let mut fit_one = |plane: Plane, data: &[f32]| {
            store
                .fit(
                    PageKey {
                        tenant: spec.tenant,
                        slot: spec.slot,
                        visit: spec.visit,
                        kv_head: spec.kv_head,
                        plane,
                        first_row: spec.first_row,
                        rows: spec.rows,
                    },
                    PlaneView {
                        floats: data,
                        stride,
                        row_width: spec.dim,
                    },
                    total,
                    &metric,
                )
                .expect("fit page at offset")
        };
        let kp = fit_one(Plane::Key, &k_data);
        let vp = fit_one(Plane::Value, &v_data);
        (kp, vp)
    }

    #[test]
    fn pack_detects_shared_and_distinct_tables_and_preserves_words() {
        let quota = Arc::new(Quota::new(0, 64 * 1024 * 1024));
        let tenant = [3u8; 32];
        let cfg = CodecConfig {
            chunk_rows: 16,
            key_bits: 2,
            value_bits: 1,
        };
        let mut s = DerivedStore::new(quota, tenant, cfg);
        let (k0_id, v0_id) = fit_pair_at(
            &mut s,
            FitSpec {
                tenant,
                slot: 0,
                visit: 2,
                kv_head: 1,
                first_row: 0,
                rows: 16,
                dim: 32,
            },
            0.0,
        );
        let (k1_id, v1_id) = {
            let stride = 2 * 32;
            let k_base = synth_rows(16, stride, 0.0);
            let v_base = synth_rows(16, stride, 1.7);
            let mut k_data = vec![0.0f32; 32 * stride];
            let mut v_data = vec![0.0f32; 32 * stride];
            k_data[16 * stride..].copy_from_slice(&k_base);
            v_data[16 * stride..].copy_from_slice(&v_base);
            let metric = identity(32);
            let ki = s
                .fit(
                    PageKey {
                        tenant,
                        slot: 0,
                        visit: 2,
                        kv_head: 1,
                        plane: Plane::Key,
                        first_row: 16,
                        rows: 16,
                    },
                    PlaneView {
                        floats: &k_data,
                        stride,
                        row_width: 32,
                    },
                    32,
                    &metric,
                )
                .expect("k1");
            let vi = s
                .fit(
                    PageKey {
                        tenant,
                        slot: 0,
                        visit: 2,
                        kv_head: 1,
                        plane: Plane::Value,
                        first_row: 16,
                        rows: 16,
                    },
                    PlaneView {
                        floats: &v_data,
                        stride,
                        row_width: 32,
                    },
                    32,
                    &metric,
                )
                .expect("v1");
            (ki, vi)
        };
        let (k2_id, v2_id) = fit_pair_at(
            &mut s,
            FitSpec {
                tenant,
                slot: 0,
                visit: 2,
                kv_head: 1,
                first_row: 32,
                rows: 16,
                dim: 32,
            },
            4.2,
        );

        let k0 = s.get(&k0_id).expect("k0");
        let v0 = s.get(&v0_id).expect("v0");
        let k1_same = s.get(&k1_id).expect("k1");
        let v1_same = s.get(&v1_id).expect("v1");
        let k2 = s.get(&k2_id).expect("k2");
        let v2 = s.get(&v2_id).expect("v2");

        let shared = DerivedPageBatch::pack(&[(k0, v0), (k1_same, v1_same)]).expect("shared pack");
        assert!(shared.table_shared);
        assert_eq!(shared.head_dim, 32);
        assert_eq!(shared.rows_per_page, 16);
        assert_eq!(shared.n_pages, 2);
        assert_eq!(shared.k_row_words, k0.row_words());
        assert_eq!(shared.v_row_words, v0.row_words());
        assert_eq!(shared.table_pages(), 1);
        assert_eq!(shared.k_inv8.len(), 32 * 32);
        assert_eq!(shared.v_inv8.len(), 32 * 32);
        assert_eq!(shared.k_aux.len(), 3 * 32);
        assert_eq!(shared.v_aux.len(), 3 * 32);
        assert_eq!(shared.k_packed.len(), 2 * 16 * k0.row_words());
        assert_eq!(shared.v_packed.len(), 2 * 16 * v0.row_words());
        assert_eq!(&shared.k_packed[..k0.packed_rows().len()], k0.packed_rows());
        assert_eq!(
            &shared.k_packed[k0.packed_rows().len()..],
            k1_same.packed_rows()
        );
        assert_eq!(&shared.v_packed[..v0.packed_rows().len()], v0.packed_rows());
        assert_eq!(
            &shared.v_packed[v0.packed_rows().len()..],
            v1_same.packed_rows()
        );
        assert!(!shared.exact_k2v1, "low-rank 16x32 fixture is non-uniform");

        let distinct = DerivedPageBatch::pack(&[(k0, v0), (k2, v2)]).expect("distinct pack");
        assert!(!distinct.table_shared);
        assert_eq!(distinct.table_pages(), 2);
        assert_eq!(distinct.k_inv8.len(), 2 * 32 * 32);
        assert_eq!(distinct.v_inv8.len(), 2 * 32 * 32);
        assert_eq!(distinct.k_aux.len(), 2 * 3 * 32);
        assert_eq!(distinct.v_aux.len(), 2 * 3 * 32);

        // Out-of-order disjoint pages preserve caller page order.
        let reversed = DerivedPageBatch::pack(&[(k2, v2), (k0, v0)]).expect("reversed pack");
        assert_eq!(
            &reversed.k_packed[..k2.packed_rows().len()],
            k2.packed_rows()
        );
        assert_eq!(
            &reversed.k_packed[k2.packed_rows().len()..],
            k0.packed_rows()
        );
    }

    #[test]
    fn pack_refuses_empty_scope_mismatch_overlap_and_bad_shape() {
        let quota = Arc::new(Quota::new(0, 64 * 1024 * 1024));
        let t0 = [1u8; 32];
        let t1 = [2u8; 32];
        let cfg = CodecConfig {
            chunk_rows: 16,
            key_bits: 2,
            value_bits: 2,
        };
        let mut s0 = DerivedStore::new(Arc::clone(&quota), t0, cfg.clone());
        let mut s1 = DerivedStore::new(quota, t1, cfg);
        let (k0_id, v0_id) = fit_pair_at(
            &mut s0,
            FitSpec {
                tenant: t0,
                slot: 0,
                visit: 0,
                kv_head: 0,
                first_row: 0,
                rows: 16,
                dim: 32,
            },
            0.1,
        );
        let (kt_id, vt_id) = fit_pair_at(
            &mut s1,
            FitSpec {
                tenant: t1,
                slot: 0,
                visit: 0,
                kv_head: 0,
                first_row: 16,
                rows: 16,
                dim: 32,
            },
            0.1,
        );
        let (kh_id, vh_id) = fit_pair_at(
            &mut s0,
            FitSpec {
                tenant: t0,
                slot: 0,
                visit: 0,
                kv_head: 1,
                first_row: 16,
                rows: 16,
                dim: 32,
            },
            0.1,
        );
        let (ks_id, vs_id) = fit_pair_at(
            &mut s0,
            FitSpec {
                tenant: t0,
                slot: 9,
                visit: 0,
                kv_head: 0,
                first_row: 16,
                rows: 16,
                dim: 32,
            },
            0.1,
        );
        let (kv_id, vv_id) = fit_pair_at(
            &mut s0,
            FitSpec {
                tenant: t0,
                slot: 0,
                visit: 3,
                kv_head: 0,
                first_row: 16,
                rows: 16,
                dim: 32,
            },
            0.1,
        );
        let (ko_id, vo_id) = fit_pair_at(
            &mut s0,
            FitSpec {
                tenant: t0,
                slot: 0,
                visit: 0,
                kv_head: 0,
                first_row: 8,
                rows: 16,
                dim: 32,
            },
            0.1,
        );
        let (kr_id, vr_id) = fit_pair_at(
            &mut s0,
            FitSpec {
                tenant: t0,
                slot: 0,
                visit: 0,
                kv_head: 0,
                first_row: 16,
                rows: 8,
                dim: 32,
            },
            0.1,
        );

        let k0 = s0.get(&k0_id).expect("k0");
        let v0 = s0.get(&v0_id).expect("v0");
        let k_tenant = s1.get(&kt_id).expect("kt");
        let v_tenant = s1.get(&vt_id).expect("vt");
        let k_head = s0.get(&kh_id).expect("kh");
        let v_head = s0.get(&vh_id).expect("vh");
        let k_slot = s0.get(&ks_id).expect("ks");
        let v_slot = s0.get(&vs_id).expect("vs");
        let k_visit = s0.get(&kv_id).expect("kv");
        let v_visit = s0.get(&vv_id).expect("vv");
        let k_overlap = s0.get(&ko_id).expect("ko");
        let v_overlap = s0.get(&vo_id).expect("vo");
        let k_rows = s0.get(&kr_id).expect("kr");
        let v_rows = s0.get(&vr_id).expect("vr");

        assert!(DerivedPageBatch::pack(&[]).is_err(), "empty");
        assert!(
            DerivedPageBatch::pack(&[(k0, v0), (k_tenant, v_tenant)]).is_err(),
            "tenant mismatch"
        );
        assert!(
            DerivedPageBatch::pack(&[(k0, v0), (k_head, v_head)]).is_err(),
            "kv_head mismatch"
        );
        assert!(
            DerivedPageBatch::pack(&[(k0, v0), (k_slot, v_slot)]).is_err(),
            "slot mismatch"
        );
        assert!(
            DerivedPageBatch::pack(&[(k0, v0), (k_visit, v_visit)]).is_err(),
            "visit mismatch"
        );
        assert!(
            DerivedPageBatch::pack(&[(k0, v0), (k_overlap, v_overlap)]).is_err(),
            "overlapping rows"
        );
        assert!(
            DerivedPageBatch::pack(&[(k0, v0), (k0, v0)]).is_err(),
            "duplicate page range"
        );
        assert!(
            DerivedPageBatch::pack(&[(k0, v0), (k_rows, v_rows)]).is_err(),
            "rows_per_page mismatch"
        );
    }

    #[test]
    fn validate_aux_and_words_catches_bad_bits_and_detects_exact_k2v1() {
        let mut exact_k = vec![0.0f32; 3 * 32];
        exact_k[64..].fill(2.0);
        let mut exact_v = vec![0.0f32; 3 * 32];
        exact_v[64..].fill(1.0);
        assert!(validate_aux_and_words(&exact_k, 32, 2, false, 2).expect("k2"));
        assert!(validate_aux_and_words(&exact_v, 32, 2, true, 1).expect("v1"));
        assert!(validate_aux_and_words(&exact_k, 32, 1, false, 2).is_err());
        assert!(validate_aux_and_words(&exact_v, 32, 1, true, 1).is_err());

        let mut non_mono = exact_k.clone();
        non_mono[64] = 0.0;
        assert!(validate_aux_and_words(&non_mono, 32, 2, false, 2).is_err());

        let mut nan_aux = exact_k.clone();
        nan_aux[0] = f32::NAN;
        assert!(validate_aux_and_words(&nan_aux, 32, 2, false, 2).is_err());

        let mut frac = exact_k;
        frac[95] = 1.5;
        assert!(validate_aux_and_words(&frac, 32, 2, false, 2).is_err());
    }
}
