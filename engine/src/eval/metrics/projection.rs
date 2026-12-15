//! Offline, matched projection comparisons. Never softmax hidden-state projections.
use crate::kernels::expert_cpu_q8g::{GROUP, Q8gRow};
use serde::Serialize;
use serde_json::{Map, Value};

pub(crate) fn error(reference: &[f64], actual: &[f64]) -> f64 {
    assert_eq!(reference.len(), actual.len());
    let squared: f64 = reference
        .iter()
        .zip(actual)
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    assert!(squared.is_finite());
    squared
}

/// The test adapter may pad a row to a Q4_K boundary. Never score the extra groups.
pub(crate) fn activation_grid(x: &[f32], q: &Q8gRow) -> (Vec<f64>, Vec<f64>, Map<String, Value>) {
    let k = x.len();
    assert!(k > 0 && k.is_multiple_of(GROUP));
    let source: Vec<_> = x.iter().copied().map(f64::from).collect();
    let mut grid = Vec::with_capacity(k);
    let mut stored = Vec::with_capacity(k);
    for (g, block) in source.as_chunks::<GROUP>().0.iter().enumerate() {
        let scale = block.iter().map(|v| v.abs()).fold(0.0, f64::max) / 127.0;
        // Hold codes fixed to isolate scale storage, not a second quantizer with different ties.
        for &code in &q.q[g * GROUP..(g + 1) * GROUP] {
            grid.push(f64::from(code) * scale);
            stored.push(f64::from(code) * f64::from(q.d[g]));
        }
    }
    let energy = source.iter().map(|v| v * v).sum::<f64>();
    let peak = source.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let rms = (energy / k as f64).sqrt();
    let crest = if rms == 0.0 { 0.0 } else { peak / rms };
    let outliers = source.iter().filter(|v| v.abs() > 3.0 * rms).count();
    let mut metrics = Map::new();
    let bytes: Vec<_> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    metrics.insert(
        "input_sha256".into(),
        crate::eval::corpus::sha256_hex(&bytes).into(),
    );
    metrics.insert("peak".into(), peak.into());
    metrics.insert("rms".into(), rms.into());
    metrics.insert("crest".into(), crest.into());
    metrics.insert("outliers_gt_3rms".into(), outliers.into());
    metrics.insert("input_energy".into(), energy.into());
    metrics.insert("residual_sse".into(), error(&source, &stored).into());
    metrics.insert(
        "endpoint_codes".into(),
        q.q[..k]
            .iter()
            .filter(|v| v.unsigned_abs() == 127)
            .count()
            .into(),
    );
    (grid, stored, metrics)
}

#[derive(Debug, Serialize)]
pub(crate) struct LogitError {
    kl_reference_to_candidate: f64,
    entropy_delta_nats: f64,
    top1_matches: bool,
    top_k: usize,
    top_k_set_matches: bool,
    reference_margin: f64,
}

/// Compare one row, with a deterministic lower-index tie break. Retain individual rows for
/// tail analysis; a matching expert set does not imply matching weights or rank order.
pub(crate) fn compare(reference: &[f64], candidate: &[f64], k: usize) -> LogitError {
    assert_eq!(reference.len(), candidate.len());
    assert!((1..reference.len()).contains(&k));
    let distribution = |row: &[f64]| {
        assert!(row.iter().all(|v| v.is_finite()));
        let mut rank: Vec<_> = (0..row.len()).collect();
        rank.sort_unstable_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
        let max = row[rank[0]];
        let ln_sum = row.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
        let log_p: Vec<_> = row.iter().map(|v| (v - max) - ln_sum).collect();
        let entropy = -log_p.iter().map(|v| v.exp() * v).sum::<f64>();
        assert!(entropy.is_finite());
        (rank, log_p, entropy)
    };
    let (mut a, p, hp) = distribution(reference);
    let (mut b, q, hq) = distribution(candidate);
    // Subtract log probabilities before exponentiation to avoid 0/0 in the tails.
    let kl = p.iter().zip(q).map(|(x, y)| x.exp() * (x - y)).sum::<f64>();
    assert!(kl.is_finite() && kl >= -1e-12);
    let reference_margin = reference[a[k - 1]] - reference[a[k]];
    let top1_matches = a[0] == b[0];
    a[..k].sort_unstable();
    b[..k].sort_unstable();
    LogitError {
        kl_reference_to_candidate: kl.max(0.0),
        entropy_delta_nats: hq - hp,
        top1_matches,
        top_k: k,
        top_k_set_matches: a[..k] == b[..k],
        reference_margin,
    }
}

#[test]
fn projection_logits_preserve_ties_sets_and_underflowed_tails() {
    let tied = [2., 2., -1000.];
    let shifted = compare(&tied, &[3., 3., -999.], 1);
    assert!(shifted.top1_matches && shifted.top_k_set_matches);
    assert_eq!(shifted.reference_margin, 0.);
    assert_eq!(shifted.kl_reference_to_candidate, 0.);
    assert_eq!(shifted.entropy_delta_nats, 0.);
    let reordered = compare(&tied, &[1., 2., -1000.], 2);
    assert!(!reordered.top1_matches && reordered.top_k_set_matches);
    assert!(reordered.entropy_delta_nats < 0.);
    let flipped = compare(&[0., -1000.], &[-1000., 0.], 1);
    assert!(!flipped.top_k_set_matches);
    assert_eq!(flipped.kl_reference_to_candidate, 1000.);
}
