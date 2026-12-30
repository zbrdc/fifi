//! The KVQ transform codec: the host reference for the derived K/V plane.
//!
//! A derived plane keeps coarse codes of K and V rows instead of exact bytes. The codes are a
//! deterministic function of the exact rows and of a table fitted once per layer and head. Thus a
//! lost plane is regenerated from the canonical store and never is the only copy of a row. This
//! module carries the pure host math of that codec. It includes the fit (table from row moments)
//! and the encoding (codes from rows). It also includes the packing (the K2V1 wire layout) and the
//! reference decode.
//!
//! Every accumulation runs in a fixed order and without fused multiply-adds, so the outputs are
//! bit-identical to the CPU reference the goldens were generated from. Staged: S0 is the codec
//! alone. S1 wires the codec as a second derived plane next to the sparse plane, under the
//! dormant executor.

use std::fmt;

use half::f16;

/// MSE-optimal uniform quantizer step in units of sigma for a Gaussian, by bit count (Max 1960).
pub(crate) const GAUSS_STEP: [f32; 9] = [
    0.0, 1.596, 0.9957, 0.5860, 0.3352, 0.1881, 0.1041, 0.0569, 0.0308,
];

/// One layer and head: the transform, the component scales and the bit allocation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Table {
    /// Dimension of a row.
    pub n: usize,
    /// V rows carry a per-token gain and code a unit-scale shape.
    pub is_v: bool,
    /// Sum of component variances before the gain split (V only).
    pub gain_den: f32,
    /// `[n]`, the mean of the fitted rows.
    pub mu: Vec<f32>,
    /// `[n*n]`, `y[c] = sum_i (x[i] - mu[i]) * fwd[i*n + c]`.
    pub fwd: Vec<f32>,
    /// `[n*n]`, `x[i] = sum_c y[c] * inv[c*n + i] + mu[i]`.
    pub inv: Vec<f32>,
    /// `[n]`, the scale of each transformed component (after the gain split for V).
    pub sigma: Vec<f32>,
    /// `[n]`, the quantizer step of each component, 0 where `bits` is 0.
    pub step: Vec<f32>,
    /// `[n]`, bits per component, each in `0..=8`.
    pub bits: Vec<u8>,
}

impl Table {
    pub(crate) fn new(n: usize, is_v: bool) -> Self {
        Self {
            n,
            is_v,
            gain_den: 0.0,
            mu: vec![0.0; n],
            fwd: vec![0.0; n * n],
            inv: vec![0.0; n * n],
            sigma: vec![0.0; n],
            step: vec![0.0; n],
            bits: vec![0; n],
        }
    }
}

/// Why a fit refused the rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FitError {
    TooFewRows,
    IndefiniteMetric,
    EigenNotConverged,
}

impl fmt::Display for FitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooFewRows => "the fit needs at least one row of positive dimension",
            Self::IndefiniteMetric => "the metric is not positive definite",
            Self::EigenNotConverged => "the eigen solver did not converge",
        })
    }
}

/// `out[n*n] += sum over rows of x x^T`, row `r` starting at `x + r*stride`.
/// Rows are summed in f32 per 256-row block in row order, the blocks in f64.
pub(crate) fn gram(x: &[f32], n_rows: usize, n: usize, stride: usize, out: &mut [f64]) {
    let blk = 256;
    let mut part = vec![0.0f32; n * n];
    for b0 in (0..n_rows).step_by(blk) {
        let b1 = (b0 + blk).min(n_rows);
        part.fill(0.0);
        for r in b0..b1 {
            let xr = &x[r * stride..r * stride + n];
            for i in 0..n {
                let v = xr[i];
                for j in i..n {
                    part[i * n + j] += v * xr[j];
                }
            }
        }
        for i in 0..n {
            for j in i..n {
                out[i * n + j] += f64::from(part[i * n + j]);
            }
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            out[j * n + i] += out[i * n + j];
        }
    }
}

/// Symmetric eigen decomposition of `a` (row-major, overwritten): eigenvectors as columns, the
/// eigenvalues ascending. Returns `None` for a QL iteration that does not converge.
#[allow(
    clippy::needless_range_loop,
    reason = "the index arithmetic is the EISPACK transpose access; an iterator form would hide the correspondence with the reference"
)]
pub(crate) fn eigh(n: usize, a: &mut [f64]) -> Result<Vec<f64>, ()> {
    if n == 0 || a.len() != n * n {
        return Err(());
    }
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    tridiagonalize(n, a, &mut d, &mut e);
    if !implicit_ql(n, a, &mut d, &mut e) {
        return Err(());
    }
    // ascending, stable for equal eigenvalues
    for i in 0..n.saturating_sub(1) {
        let (mut k, mut p) = (i, d[i]);
        for j in i + 1..n {
            if d[j] < p {
                k = j;
                p = d[j];
            }
        }
        if k != i {
            d.swap(i, k);
            for j in 0..n {
                a.swap(i * n + j, k * n + j);
            }
        }
    }
    // the solvers ran on the transpose: restore the row-major layout
    for i in 0..n {
        for j in i + 1..n {
            a.swap(i * n + j, j * n + i);
        }
    }
    Ok(d)
}

// EISPACK tred2 on the transpose (`V(i, j)` is `a[j*n + i]`), so the inner loops over k
// read contiguous memory: the lower triangle of V is the upper triangle of `a`.
fn tridiagonalize(n: usize, a: &mut [f64], d: &mut [f64], e: &mut [f64]) {
    for i in 0..n {
        for j in 0..i {
            a[j * n + i] = a[i * n + j];
        }
    }
    for j in 0..n {
        d[j] = a[j * n + n - 1];
    }
    for i in (1..n).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for &v in &d[..i] {
            scale += v.abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = a[j * n + i - 1];
                a[j * n + i] = 0.0;
                a[i * n + j] = 0.0;
            }
        } else {
            for v in &mut d[..i] {
                *v /= scale;
                h += *v * *v;
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            e[..i].fill(0.0);
            for j in 0..i {
                f = d[j];
                a[i * n + j] = f;
                g = e[j] + a[j * n + j] * f;
                for k in j + 1..i {
                    g += a[j * n + k] * d[k];
                    e[k] += a[j * n + k] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    a[j * n + k] -= f * e[k] + g * d[k];
                }
                d[j] = a[j * n + i - 1];
                a[j * n + i] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..n.saturating_sub(1) {
        a[i * n + n - 1] = a[i * n + i];
        a[i * n + i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = a[(i + 1) * n + k] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += a[(i + 1) * n + k] * a[j * n + k];
                }
                for k in 0..=i {
                    a[j * n + k] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            a[(i + 1) * n + k] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = a[j * n + n - 1];
        a[j * n + n - 1] = 0.0;
    }
    a[(n - 1) * n + n - 1] = 1.0;
    e[0] = 0.0;
}

// EISPACK tql2, also on the transpose (`T(i, j)` is `a[j*n + i]`). Returns false after
// 100 iterations on one eigenvalue.
fn implicit_ql(n: usize, a: &mut [f64], d: &mut [f64], e: &mut [f64]) -> bool {
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1: f64 = 0.0;
    let eps = f64::EPSILON;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 && e[m].abs() > eps * tst1 {
            m += 1;
        }
        if m > l {
            let mut iter = 0;
            loop {
                iter += 1;
                if iter > 100 {
                    return false;
                }
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for v in &mut d[l + 2..n] {
                    *v -= h;
                }
                f += h;
                p = d[m];
                let (mut c, mut c2, mut c3) = (1.0, 1.0, 1.0);
                let el1 = e[l + 1];
                let (mut s, mut s2) = (0.0, 0.0);
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for k in 0..n {
                        h = a[(i + 1) * n + k];
                        a[(i + 1) * n + k] = s * a[i * n + k] + c * h;
                        a[i * n + k] = c * a[i * n + k] - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    true
}

fn cholesky(n: usize, a: &mut [f64]) -> bool {
    for j in 0..n {
        let mut s = a[j * n + j];
        for k in 0..j {
            s -= a[j * n + k] * a[j * n + k];
        }
        if s <= 0.0 {
            return false;
        }
        let ljj = s.sqrt();
        a[j * n + j] = ljj;
        for i in j + 1..n {
            let mut v = a[i * n + j];
            for k in 0..j {
                v -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = v / ljj;
        }
        for i in 0..j {
            a[i * n + j] = 0.0;
        }
    }
    true
}

fn lower_inverse(n: usize, l: &[f64]) -> Vec<f64> {
    let mut r = vec![0.0; n * n];
    for j in 0..n {
        r[j * n + j] = 1.0 / l[j * n + j];
        for i in j + 1..n {
            let mut s = 0.0;
            for k in j..i {
                s += l[i * n + k] * r[k * n + j];
            }
            r[i * n + j] = -s / l[i * n + i];
        }
    }
    r
}

// S = L^T (cov / n_tok) L, the covariance in the whitened metric coordinates, symmetrized.
fn cov_in_metric(n: usize, l: &[f64], cov: &[f64], n_tok: usize) -> Vec<f64> {
    let mut tmp = vec![0.0; n * n];
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let v = cov[i * n + k] / n_tok as f64;
            for j in 0..=k {
                tmp[i * n + j] += v * l[k * n + j];
            }
        }
    }
    for k in 0..n {
        for i in 0..=k {
            let v = l[k * n + i];
            for j in 0..n {
                s[i * n + j] += v * tmp[k * n + j];
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (s[i * n + j] + s[j * n + i]);
            s[i * n + j] = v;
            s[j * n + i] = v;
        }
    }
    s
}

// fwd = L U and inv = U^T L^-1 with U the eigenvector columns of `u`; the sums run over
// k in increasing order, the loops over the output are inside.
fn forward_inverse(n: usize, l: &[f64], linv: &[f64], u: &[f64]) -> (Vec<f32>, Vec<f32>) {
    let mut acc = vec![0.0; n];
    let mut fwd = vec![0.0f32; n * n];
    let mut inv = vec![0.0f32; n * n];
    for i in 0..n {
        acc.fill(0.0);
        for k in 0..=i {
            let v = l[i * n + k];
            let uk = &u[k * n..k * n + n];
            for c in 0..n {
                acc[c] += v * uk[c];
            }
        }
        for c in 0..n {
            fwd[i * n + c] = acc[c] as f32;
        }
    }
    for c in 0..n {
        acc.fill(0.0);
        for k in 0..n {
            let v = u[k * n + c];
            let lk = &linv[k * n..k * n + n];
            for j in 0..=k {
                acc[j] += v * lk[j];
            }
        }
        for j in 0..n {
            inv[c * n + j] = acc[j] as f32;
        }
    }
    (fwd, inv)
}

/// Integer bits per component: reverse water-filling of the component variances,
/// sum `round(avg_bits * n)`, each in `0..=max_bits`.
pub(crate) fn alloc_bits(var: &[f64], avg_bits: f32, max_bits: u8) -> Vec<u8> {
    let n = var.len();
    if n == 0 {
        return Vec::new();
    }
    let max_bits = i64::from(max_bits);
    let target =
        ((f64::from(avg_bits) * n as f64).round_ties_even() as i64).clamp(0, n as i64 * max_bits);
    let mut ideal: Vec<f64> = var.iter().map(|&v| 0.5 * v.max(1e-30).log2()).collect();
    let mut lo = ideal.iter().copied().fold(f64::INFINITY, f64::min) - 20.0;
    let mut hi = ideal.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 20.0;
    let mut th = 0.0;
    for _ in 0..60 {
        th = (lo + hi) / 2.0;
        let sum: f64 = ideal
            .iter()
            .map(|&x| (x - th).clamp(0.0, max_bits as f64))
            .sum();
        if sum > target as f64 {
            lo = th;
        } else {
            hi = th;
        }
    }
    let mut b = vec![0i64; n];
    let mut sum = 0i64;
    for c in 0..n {
        ideal[c] -= th;
        // round half to even
        b[c] = ideal[c].round_ties_even().clamp(0.0, max_bits as f64) as i64;
        sum += b[c];
    }
    // one bit per pass; ties go to the lowest index
    while sum != target {
        let mut best = None;
        for c in 0..n {
            let in_range = if sum > target {
                b[c] > 0
            } else {
                b[c] < max_bits
            };
            let better = match best {
                None => true,
                Some(best) if sum > target => b[c] as f64 - ideal[c] > b[best] as f64 - ideal[best],
                Some(best) => b[c] as f64 - ideal[c] < b[best] as f64 - ideal[best],
            };
            if in_range && better {
                best = Some(c);
            }
        }
        let Some(best) = best else { break };
        if sum > target {
            b[best] -= 1;
            sum -= 1;
        } else {
            b[best] += 1;
            sum += 1;
        }
    }
    b.into_iter().map(|x| x as u8).collect()
}

/// Bits (reverse water-filling of sigma^2) and the step of each component from sigma.
pub(crate) fn fit_bits(t: &mut Table, avg_bits: f32) {
    let var: Vec<f64> = t
        .sigma
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .collect();
    t.bits = alloc_bits(&var, avg_bits, 8);
    t.step = (0..t.n)
        .map(|c| GAUSS_STEP[t.bits[c] as usize] * t.sigma[c])
        .collect();
}

/// Uniform bit allocation (`avg_bits` rounded and clamped to `0..=8`) and Gaussian step per
/// component.
pub(crate) fn fit_bits_uniform(t: &mut Table, avg_bits: f32) {
    let b = avg_bits.round_ties_even().clamp(0.0, 8.0) as u8;
    t.bits = vec![b; t.n];
    t.step = (0..t.n)
        .map(|c| GAUSS_STEP[b as usize] * t.sigma[c])
        .collect();
}

/// Fits the table from row moments: `mu` is the mean, and `cov` is the sum over rows of
/// `(x - mu)(x - mu)^T`. `metric[n*n]` is the quadratic error metric. Sets everything but `bits`
/// and `step`. Returns the ridge the metric needed: 1e-6 of its mean diagonal for a
/// well-conditioned metric. A metric from few queries can need 1e-4 or 1e-2.
pub(crate) fn fit_cov(
    t: &mut Table,
    mu: &[f32],
    cov: &[f64],
    n_tok: usize,
    metric: &[f64],
    is_v: bool,
) -> Result<f64, FitError> {
    let n = mu.len();
    if n_tok < 1 || n < 1 {
        return Err(FitError::TooFewRows);
    }
    let tr: f64 = (0..n).map(|i| metric[i * n + i]).sum();
    let mut chol = None;
    for ridge in [1e-6, 1e-4, 1e-2] {
        let mut l = metric.to_vec();
        for i in 0..n {
            l[i * n + i] += ridge * tr / n as f64;
        }
        if cholesky(n, &mut l) {
            chol = Some((ridge, l));
            break;
        }
    }
    let Some((ridge, l)) = chol else {
        return Err(FitError::IndefiniteMetric);
    };
    let mut s = cov_in_metric(n, &l, cov, n_tok);
    let lam = eigh(n, &mut s).map_err(|_| FitError::EigenNotConverged)?;
    t.n = n;
    t.is_v = is_v;
    t.mu = mu.to_vec();
    let linv = lower_inverse(n, &l);
    (t.fwd, t.inv) = forward_inverse(n, &l, &linv, &s);
    t.sigma = lam.iter().map(|&v| v.max(1e-30).sqrt() as f32).collect();
    t.gain_den = 0.0;
    if is_v {
        let den: f64 = t.sigma.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        t.gain_den = den as f32;
    }
    Ok(ridge)
}

// c[r][j] = sum_i a[r][i] b[i][j], i in increasing order
fn matmul_rows(a: &[f32], n_rows: usize, k: usize, b: &[f32], m: usize, c: &mut [f32]) {
    for r in 0..n_rows {
        let ar = &a[r * k..r * k + k];
        let cr = &mut c[r * m..r * m + m];
        cr.fill(0.0);
        for i in 0..k {
            let v = ar[i];
            let bi = &b[i * m..i * m + m];
            for j in 0..m {
                cr[j] += v * bi[j];
            }
        }
    }
}

/// The fit and the codes of the rows `x[n_tok*n]`: the table from their moments under
/// the `metric[n*n]`, with `avg_bits` bits per component. Returns the ridge the metric
/// needed. K takes a zero dimension, V the per-token gain split.
pub(crate) fn fit(
    t: &mut Table,
    x: &[f32],
    metric: &[f64],
    avg_bits: f32,
    is_v: bool,
) -> Result<f64, FitError> {
    fit_with_uniform(t, x, metric, avg_bits, is_v, false)
}

/// Same as [`fit`], optionally assigning a uniform bit width (`fit_bits_uniform`) to every
/// component with `uniform_bits` set to `true`. Then SIMD/warp decoders can take the zero-shuffle
/// uniform fast path.
pub(crate) fn fit_with_uniform(
    t: &mut Table,
    x: &[f32],
    metric: &[f64],
    avg_bits: f32,
    is_v: bool,
    uniform_bits: bool,
) -> Result<f64, FitError> {
    let n = t.n;
    let n_tok = x.len().checked_div(n).unwrap_or(0);
    if n_tok < 1 || n < 1 {
        return Err(FitError::TooFewRows);
    }
    let mut s = vec![0.0f64; n];
    for r in 0..n_tok {
        for i in 0..n {
            s[i] += f64::from(x[r * n + i]);
        }
    }
    let mu: Vec<f32> = s.iter().map(|&v| (v / n_tok as f64) as f32).collect();
    let xc: Vec<f32> = x
        .iter()
        .zip(mu.iter().cycle())
        .map(|(&v, &m)| v - m)
        .collect();
    let mut cov = vec![0.0; n * n];
    gram(&xc, n_tok, n, n, &mut cov);
    let ridge = fit_cov(t, &mu, &cov, n_tok, metric, is_v)?;
    if is_v {
        // the scale of the shape y / g replaces sigma before the bit allocation
        let mut y = vec![0.0f32; n_tok * n];
        matmul_rows(&xc, n_tok, n, &t.fwd, n, &mut y);
        let mut a = vec![0.0f64; n];
        for yr in y.chunks_exact(n) {
            let ss: f64 = yr.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let g = (ss / f64::from(t.gain_den)).sqrt() as f32 + 1e-8;
            for c in 0..n {
                let v = yr[c] / g;
                a[c] += f64::from(v) * f64::from(v);
            }
        }
        for (s, &v) in t.sigma.iter_mut().zip(&a) {
            *s = (v / n_tok as f64).sqrt() as f32;
        }
    }
    if uniform_bits {
        fit_bits_uniform(t, avg_bits);
    } else {
        fit_bits(t, avg_bits);
    }
    Ok(ridge)
}

/// Codes `codes[n_tok*n]` of the rows `x` in `[-2^(b-1), 2^(b-1) - 1]`, 0 for `b == 0`.
/// `gain[n_tok]` receives the per-token gain of V (leave it empty for K).
pub(crate) fn encode(t: &Table, x: &[f32], codes: &mut [i8], gain: &mut [f32]) {
    let n = t.n;
    let n_tok = codes.len() / n;
    let mut y = vec![0.0f32; n];
    for r in 0..n_tok {
        let xc: Vec<f32> = (0..n).map(|i| x[r * n + i] - t.mu[i]).collect();
        matmul_rows(&xc, 1, n, &t.fwd, n, &mut y);
        if t.is_v {
            let ss: f64 = y.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let g = (ss / f64::from(t.gain_den)).sqrt() as f32 + 1e-8;
            for v in &mut y {
                *v /= g;
            }
            gain[r] = g;
        }
        for c in 0..n {
            let b = t.bits[c];
            codes[r * n + c] = if b == 0 {
                0
            } else {
                let half = (1u32 << (b - 1)) as f32;
                (y[c] / t.step[c]).floor().clamp(-half, half - 1.0) as i8
            };
        }
    }
}

/// Reference decode: the rows back from the codes, `(code + 0.5) * step` per component.
pub(crate) fn decode(t: &Table, codes: &[i8], gain: &[f32], x: &mut [f32]) {
    let n = t.n;
    let n_tok = codes.len() / n;
    let mut yq = vec![0.0f32; n];
    for r in 0..n_tok {
        let g = if t.is_v { gain[r] } else { 1.0 };
        for c in 0..n {
            yq[c] = if t.bits[c] != 0 {
                (f32::from(codes[r * n + c]) + 0.5) * t.step[c] * g
            } else {
                0.0
            };
        }
        for i in 0..n {
            let acc: f32 = (0..n).map(|c| yq[c] * t.inv[c * n + i]).sum();
            x[r * n + i] = acc + t.mu[i];
        }
    }
}

/// Components by decreasing bit count: the order of the codes in a packed row.
pub(crate) fn pack_perm(t: &Table) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..t.n).collect();
    perm.sort_by_key(|&c| std::cmp::Reverse(t.bits[c]));
    perm
}

/// 32-bit words of one packed row without the gain word.
pub(crate) fn pack_words(t: &Table) -> usize {
    let sum: usize = t.bits.iter().map(|&b| usize::from(b)).sum();
    sum.div_ceil(32)
}

/// Codes `[n_tok][n]` in codec order to rows `[n_tok][n_words + (V ? 1 : 0)]`: offset
/// binary codes in `perm` order, little-endian bit packing, then the fp16 gain of V.
pub(crate) fn pack_rows(t: &Table, codes: &[i8], gain: &[f32], rows: &mut [u32]) {
    let n_words = pack_words(t);
    let row_words = n_words + usize::from(t.is_v);
    if row_words == 0 {
        return;
    }
    let perm = pack_perm(t);
    for (r, row) in rows.chunks_exact_mut(row_words).enumerate() {
        row.fill(0);
        let cr = &codes[r * t.n..r * t.n + t.n];
        let mut o = 0usize;
        for &c in &perm {
            let b = usize::from(t.bits[c]);
            if b == 0 {
                continue;
            }
            let u = (i32::from(cr[c]) + (1 << (b - 1))) as u32 & ((1u32 << b) - 1);
            row[o / 32] |= u << (o % 32);
            if o % 32 + b > 32 {
                row[o / 32 + 1] |= u >> (32 - o % 32);
            }
            o += b;
        }
        if t.is_v {
            row[n_words] = u32::from(f16::from_f32(gain[r]).to_bits());
        }
    }
}

/// The inverse of `pack_rows`: codes `[n_tok][n]` in codec order and the fp16 gain
/// of V back from packed rows.
pub(crate) fn unpack_rows(t: &Table, rows: &[u32], codes: &mut [i8], gain: &mut [f32]) {
    let n_words = pack_words(t);
    let row_words = n_words + usize::from(t.is_v);
    if row_words == 0 {
        codes.fill(0);
        return;
    }
    let perm = pack_perm(t);
    for (r, row) in rows.chunks_exact(row_words).enumerate() {
        let mut o = 0usize;
        for &c in &perm {
            let b = usize::from(t.bits[c]);
            if b == 0 {
                codes[r * t.n + c] = 0;
                continue;
            }
            let shift = o % 32;
            let mut u = row[o / 32] >> shift;
            if shift + b > 32 {
                u |= row[o / 32 + 1] << (32 - shift);
            }
            u &= (1u32 << b) - 1;
            codes[r * t.n + c] = (u as i32 - (1 << (b - 1))) as i8;
            o += b;
        }
        if t.is_v {
            gain[r] = f16::from_bits(row[n_words] as u16).to_f32();
        }
    }
}

/// The dequantization table of the device kernel: `inv[n*n]` int8, one scale per
/// component (max absolute coefficient to 127), and `aux[3n]` = step * scale, `mu`, bits.
pub(crate) fn pack_table(t: &Table, inv: &mut [i8], aux: &mut [f32]) {
    let n = t.n;
    let perm = pack_perm(t);
    for (c, &pc) in perm.iter().enumerate() {
        let row = &t.inv[pc * n..pc * n + n];
        let m = if t.bits[pc] != 0 {
            row.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
        } else {
            0.0
        };
        let s = m / 127.0;
        for i in 0..n {
            let q = if s > 0.0 {
                (row[i] / s).round_ties_even().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            // K stores [component][dim], V stores [dim][component]
            inv[if t.is_v { c * n + i } else { i * n + c }] = q;
        }
        aux[c] = if t.bits[pc] != 0 { t.step[pc] * s } else { 0.0 };
        aux[2 * n + c] = f32::from(t.bits[pc]);
    }
    aux[n..2 * n].copy_from_slice(&t.mu);
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    // The goldens are the outputs of the external CPU reference (the fixture manifest
    // in tests/fixtures/README.md): every array as an FNV-1a digest of its raw bytes.
    // The digests hold where libm's log2 and hypot are glibc's; other libms differ in
    // the last bit of the eigen basis, so only Linux asserts them. glibc's hypot itself
    // moved between 2.31 and 2.35, which changes three arrays of `fit_v`, so the fixture
    // holds two recorded profiles: set 1 for glibc 2.35 and 2.42, set 2 for glibc 2.31
    // (x86-64 and aarch64). The forward digest of the fitted table selects the profile.
    const GOLDENS: &str = include_str!("../../tests/fixtures/kvq-codec-goldens.txt");
    // Read only by the recorded-profile tests, which are Linux-only.
    #[cfg(target_os = "linux")]
    const GOLDENS_GLIBC_2_31: &str =
        include_str!("../../tests/fixtures/kvq-codec-goldens-glibc-2.31.txt");

    trait Le {
        fn push_le(&self, out: &mut Vec<u8>);
    }
    macro_rules! le {
        ($($t:ty),*) => {$(
            impl Le for $t {
                fn push_le(&self, out: &mut Vec<u8>) {
                    out.extend_from_slice(&self.to_le_bytes());
                }
            }
        )*};
    }
    le!(f32, f64, i32, u32, u8);
    impl Le for i8 {
        fn push_le(&self, out: &mut Vec<u8>) {
            out.push(*self as u8);
        }
    }

    fn digest<T: Le>(v: &[T]) -> u64 {
        let mut bytes = Vec::new();
        for x in v {
            x.push_le(&mut bytes);
        }
        bytes.iter().fold(0xcbf29ce484222325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
    }

    // the golden generator: a 64-bit LCG, the same draws in the same order as the driver
    struct Lcg(u64);
    impl Lcg {
        fn u24(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 40
        }
        fn u01(&mut self) -> f64 {
            self.u24() as f64 / 16777216.0
        }
        fn upm1(&mut self) -> f64 {
            2.0 * self.u01() - 1.0
        }
    }

    fn make_rows(t: usize, n: usize, seed: u64) -> Vec<f32> {
        let mut s = Lcg(seed);
        let mu0: Vec<f64> = (0..n).map(|_| s.upm1()).collect();
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                l[i * n + j] = s.upm1() / (1.0 + i as f64);
            }
        }
        let mut x = Vec::with_capacity(t * n);
        for _ in 0..t {
            let z: Vec<f64> = (0..n).map(|_| s.upm1()).collect();
            for i in 0..n {
                let mut acc = mu0[i];
                for j in 0..=i {
                    acc += l[i * n + j] * z[j];
                }
                x.push(acc as f32);
            }
        }
        x
    }

    fn metric_identity(n: usize) -> Vec<f64> {
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            m[i * n + i] = 1.0 / n as f64;
        }
        m
    }

    // B^T B / n with B[i][j] = u / n: a random full-rank metric for the V cases
    fn metric_spd(n: usize, seed: u64) -> Vec<f64> {
        let mut s = Lcg(seed);
        let b: Vec<f64> = (0..n * n).map(|_| s.upm1() / n as f64).collect();
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let acc: f64 = (0..n).map(|k| b[k * n + i] * b[k * n + j]).sum();
                m[i * n + j] = acc / n as f64;
            }
        }
        m
    }

    struct Case {
        name: String,
        n: usize,
        n_tok: usize,
        is_v: bool,
        avg_bits: f32,
        max_bits: u8,
        seed: u64,
        n_words: usize,
        expected: BTreeMap<String, u64>,
        sq_err: f64,
        sq_dev: f64,
    }

    fn parse_goldens(text: &str) -> Vec<Case> {
        let mut cases: Vec<Case> = Vec::new();
        for line in text.lines() {
            let w: Vec<&str> = line.split_whitespace().collect();
            match w.first().copied() {
                Some("case") => {
                    let mut c = Case {
                        name: w[1].to_string(),
                        n: w[3].parse().unwrap(),
                        n_tok: 0,
                        is_v: false,
                        avg_bits: 0.0,
                        max_bits: 8,
                        seed: 0,
                        n_words: 0,
                        expected: BTreeMap::new(),
                        sq_err: 0.0,
                        sq_dev: 0.0,
                    };
                    for pair in w[4..].chunks(2) {
                        match pair[0] {
                            "n_tok" => c.n_tok = pair[1].parse().unwrap(),
                            "is_v" => c.is_v = pair[1] == "1",
                            "avg_bits" => {
                                c.avg_bits =
                                    f32::from_bits(u32::from_str_radix(pair[1], 16).unwrap())
                            }
                            "max_bits" => c.max_bits = pair[1].parse().unwrap(),
                            "seed" => c.seed = pair[1].parse().unwrap(),
                            other => panic!("unknown key {other}"),
                        }
                    }
                    cases.push(c);
                }
                Some("gain_den") => {
                    let c = cases.last_mut().unwrap();
                    c.expected.insert(
                        "gain_den".to_string(),
                        u64::from(u32::from_str_radix(w[1], 16).unwrap()),
                    );
                }
                Some("n_words") => cases.last_mut().unwrap().n_words = w[1].parse().unwrap(),
                Some("sq_err") => {
                    let c = cases.last_mut().unwrap();
                    c.sq_err = f64::from_bits(u64::from_str_radix(w[1], 16).unwrap());
                    c.sq_dev = f64::from_bits(u64::from_str_radix(w[3], 16).unwrap());
                }
                Some("#") | None => {}
                Some(_) => {
                    let c = cases.last_mut().unwrap();
                    assert_eq!(w[1], "fnv1a64");
                    c.expected
                        .insert(w[0].to_string(), u64::from_str_radix(w[2], 16).unwrap());
                }
            }
        }
        cases
    }

    fn check(c: &Case, what: &str, got: u64) {
        let want = c.expected[what];
        assert_eq!(
            got, want,
            "{}: {what} digest {got:016x}, the reference gave {want:016x}",
            c.name
        );
    }

    #[test]
    fn alloc_bits_matches_the_reference() {
        let cases = parse_goldens(GOLDENS);
        for c in cases.iter().filter(|c| c.n_tok == 0) {
            let var: Vec<f64> = match c.name.as_str() {
                "alloc_flat" | "alloc_flat_lo" | "alloc_flat_hi" => vec![1.0; c.n],
                _ => (0..c.n).map(|i| (-(i as f64) / 16.0).exp()).collect(),
            };
            check(c, "var", digest(&var));
            let bits: Vec<i32> = alloc_bits(&var, c.avg_bits, c.max_bits)
                .iter()
                .map(|&b| i32::from(b))
                .collect();
            check(c, "bits", digest(&bits));
            let sum: usize = bits.iter().map(|&b| b as usize).sum();
            assert_eq!(
                sum,
                (f64::from(c.avg_bits) * c.n as f64).round() as usize,
                "{}",
                c.name
            );
            assert!(
                bits.iter().all(|&b| b <= i32::from(c.max_bits)),
                "{}",
                c.name
            );
        }
    }

    #[test]
    fn alloc_bits_spreads_the_budget() {
        // a flat variance spends avg bits everywhere; a steep one drops to the cap
        assert_eq!(alloc_bits(&[1.0; 8], 3.0, 8), vec![3; 8]);
        assert_eq!(alloc_bits(&[1.0; 8], 0.0, 8), vec![0; 8]);
        assert_eq!(alloc_bits(&[1.0; 8], 8.0, 8), vec![8; 8]);
        let bits = alloc_bits(&[1e9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 2.0, 8);
        assert_eq!(bits.iter().map(|&b| usize::from(b)).sum::<usize>(), 16);
        assert_eq!(bits[0], 8);
    }

    fn fitted(c: &Case) -> (Vec<f32>, Table, Vec<i8>, Vec<f32>) {
        let x = make_rows(c.n_tok, c.n, c.seed);
        let metric = if c.is_v {
            metric_spd(c.n, 3)
        } else {
            metric_identity(c.n)
        };
        let mut t = Table::new(c.n, c.is_v);
        let mut gain = vec![0.0f32; if c.is_v { c.n_tok } else { 0 }];
        fit(&mut t, &x, &metric, c.avg_bits, c.is_v).unwrap();
        let mut codes = vec![0i8; c.n_tok * c.n];
        encode(&t, &x, &mut codes, &mut gain);
        (x, t, codes, gain)
    }

    /// The arrays the reference records for one case, as this libm computes them.
    #[cfg(target_os = "linux")]
    struct Computed {
        is_v: bool,
        metric: Vec<f64>,
        x: Vec<f32>,
        table: Table,
        codes: Vec<i8>,
        gain: Vec<f32>,
        perm: Vec<usize>,
        rows: Vec<u32>,
        inv8: Vec<i8>,
        aux: Vec<f32>,
        xhat: Vec<f32>,
        sq_err: f64,
        sq_dev: f64,
    }

    #[cfg(target_os = "linux")]
    fn compute(c: &Case) -> Computed {
        let metric = if c.is_v {
            metric_spd(c.n, 3)
        } else {
            metric_identity(c.n)
        };
        let (x, table, codes, gain) = fitted(c);
        let perm = pack_perm(&table);
        let mut rows = vec![0u32; c.n_tok * (c.n_words + usize::from(c.is_v))];
        pack_rows(&table, &codes, &gain, &mut rows);
        let mut inv8 = vec![0i8; c.n * c.n];
        let mut aux = vec![0.0f32; 3 * c.n];
        pack_table(&table, &mut inv8, &mut aux);
        let mut xhat = vec![0.0f32; c.n_tok * c.n];
        decode(&table, &codes, &gain, &mut xhat);
        // the error sums are f64 reductions of the same rows
        let (sq_err, sq_dev) = xhat.iter().zip(&x).zip(table.mu.iter().cycle()).fold(
            (0.0, 0.0),
            |(se, sd), ((&h, &v), &m)| {
                (
                    se + (f64::from(h) - f64::from(v)).powi(2),
                    sd + (f64::from(v) - f64::from(m)).powi(2),
                )
            },
        );
        Computed {
            is_v: c.is_v,
            metric,
            x,
            table,
            codes,
            gain,
            perm,
            rows,
            inv8,
            aux,
            xhat,
            sq_err,
            sq_dev,
        }
    }

    /// Every digest the fixture records, under the fixture's names.
    #[cfg(target_os = "linux")]
    fn digests(k: &Computed) -> Vec<(&'static str, u64)> {
        let t = &k.table;
        let mut d = vec![
            ("metric", digest(&k.metric)),
            ("x", digest(&k.x)),
            ("mu", digest(&t.mu)),
            ("fwd", digest(&t.fwd)),
            ("inv", digest(&t.inv)),
            ("sigma", digest(&t.sigma)),
            (
                "bits",
                digest(&t.bits.iter().map(|&b| i32::from(b)).collect::<Vec<_>>()),
            ),
            ("step", digest(&t.step)),
            ("codes", digest(&k.codes)),
        ];
        if k.is_v {
            d.push(("gain", digest(&k.gain)));
        }
        d.extend([
            (
                "perm",
                digest(&k.perm.iter().map(|&p| p as i32).collect::<Vec<_>>()),
            ),
            (
                "rows",
                digest(&k.rows.iter().map(|&w| w as i32).collect::<Vec<_>>()),
            ),
            ("inv8", digest(&k.inv8)),
            ("aux", digest(&k.aux)),
            ("xhat", digest(&k.xhat)),
        ]);
        d
    }

    /// The recorded profiles: the libms each set holds on, and the set. Both list the same
    /// cases in the same order.
    #[cfg(target_os = "linux")]
    fn recorded() -> Vec<(&'static str, Vec<Case>)> {
        vec![
            ("glibc 2.35 and 2.42", parse_goldens(GOLDENS)),
            ("glibc 2.31", parse_goldens(GOLDENS_GLIBC_2_31)),
        ]
    }

    #[cfg(target_os = "linux")]
    fn check_recorded(c: &Case, k: &Computed) {
        assert_eq!(pack_words(&k.table), c.n_words, "{}", c.name);
        assert_eq!(
            u64::from(k.table.gain_den.to_bits()),
            c.expected["gain_den"],
            "{}: gain_den",
            c.name
        );
        for (what, got) in digests(k) {
            check(c, what, got);
        }
        assert!(
            (k.sq_err - c.sq_err).abs() <= 1e-12 * c.sq_err,
            "{}: sq_err {} vs {}",
            c.name,
            k.sq_err,
            c.sq_err
        );
        assert!(
            (k.sq_dev - c.sq_dev).abs() <= 1e-12 * c.sq_dev,
            "{}: sq_dev {} vs {}",
            c.name,
            k.sq_dev,
            c.sq_dev
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn fit_encode_pack_match_the_reference() {
        let sets = recorded();
        for (i, first) in sets[0].1.iter().enumerate().filter(|(_, c)| c.n_tok > 0) {
            let k = compute(first);
            // the reference's arrays on this libm: the set whose forward digest it fits
            let fwd = digest(&k.table.fwd);
            let found = sets
                .iter()
                .find_map(|(libm, s)| (s[i].expected["fwd"] == fwd).then_some((*libm, &s[i])));
            let Some((_libm, c)) = found else {
                let libc = std::process::Command::new("getconf")
                    .arg("GNU_LIBC_VERSION")
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
                    .unwrap_or_else(|| "an unknown libc".to_owned());
                panic!(
                    "{}: {} on {} has no recorded profile for forward digest {fwd:016x}; recorded: {}",
                    first.name,
                    libc,
                    std::env::consts::ARCH,
                    sets.iter()
                        .map(|(libm, s)| format!("{libm} {:016x}", s[i].expected["fwd"]))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            };
            check_recorded(c, &k);
        }
    }

    // What holds on every libm: the inverse undoes the forward transform (the columns of
    // `fwd` are orthonormal in the metric's coordinates, `fwd = L U` with `inv = U^T L^-1`, so
    // their Euclidean norm is not 1 and `inv^T inv = M^-1` turns that statement into this
    // one), the codes cost no more error than the spread they describe, and everything
    // outside the three transform arrays of `fit_v` is set 1 on every recorded glibc.
    #[cfg(target_os = "linux")]
    #[test]
    fn fit_encode_pack_hold_the_portable_invariants() {
        for c in parse_goldens(GOLDENS).iter().filter(|c| c.n_tok > 0) {
            let k = compute(c);
            assert_eq!(pack_words(&k.table), c.n_words, "{}", c.name);
            let n = c.n;
            for i in 0..n {
                for j in 0..n {
                    let product: f64 = (0..n)
                        .map(|r| {
                            f64::from(k.table.inv[i * n + r]) * f64::from(k.table.fwd[r * n + j])
                        })
                        .sum();
                    let want = f64::from(i == j);
                    assert!(
                        (product - want).abs() <= 1e-5,
                        "{}: inverse times forward at ({i}, {j}) is {product}",
                        c.name
                    );
                }
            }
            assert!(
                k.sq_err <= k.sq_dev,
                "{}: error {} exceeds the spread {}",
                c.name,
                k.sq_err,
                k.sq_dev
            );
            let identical = [
                "x", "metric", "mu", "bits", "step", "codes", "gain", "perm", "rows", "inv8",
                "aux", "xhat",
            ];
            for (what, got) in digests(&k).into_iter().filter(|d| identical.contains(&d.0)) {
                check(c, what, got);
            }
            assert!(
                (k.sq_err - c.sq_err).abs() <= 1e-12 * c.sq_err,
                "{}: sq_err {} vs {}",
                c.name,
                k.sq_err,
                c.sq_err
            );
            assert!(
                (k.sq_dev - c.sq_dev).abs() <= 1e-12 * c.sq_dev,
                "{}: sq_dev {} vs {}",
                c.name,
                k.sq_dev,
                c.sq_dev
            );
        }
    }

    // every platform: the pipeline is a function of its inputs
    #[test]
    fn fit_is_deterministic() {
        let c = parse_goldens(GOLDENS)
            .into_iter()
            .find(|c| c.name == "fit_v")
            .unwrap();
        let a = fitted(&c);
        let b = fitted(&c);
        assert_eq!(a.1, b.1);
        assert_eq!(a.2, b.2);
        assert_eq!(a.3, b.3);
    }

    #[test]
    fn fit_refuses_few_rows() {
        let mut t = Table::new(4, false);
        let err = fit(&mut t, &[], &metric_identity(4), 2.0, false).unwrap_err();
        assert_eq!(err, FitError::TooFewRows);
    }

    #[test]
    fn fit_reports_the_ridge_of_an_indefinite_metric() {
        // roundoff can leave a metric from few queries with small negative eigenvalues;
        // the first ridge above them is reported, 1e-4 here and 1e-2 for a deeper dip
        for (dip, ridge) in [(1e-5, 1e-4), (1e-3, 1e-2)] {
            let x = make_rows(64, 2, 5);
            let metric = vec![1.0, 0.0, 0.0, -dip];
            let mut t = Table::new(2, false);
            assert_eq!(fit(&mut t, &x, &metric, 2.0, false), Ok(ridge), "dip {dip}");
        }
    }

    // the rotation must earn its bits: at the same bit count the transformed codes
    // reconstruct the rows no worse than a plain per-dimension quantizer
    #[test]
    fn transform_beats_plain_quantization_at_equal_bits() {
        let (n, n_tok) = (128, 300);
        let x = make_rows(n_tok, n, 7);
        let mut t = Table::new(n, false);
        fit(&mut t, &x, &metric_identity(n), 2.0, false).unwrap();
        assert_eq!(t.bits.iter().map(|&b| usize::from(b)).sum::<usize>(), 2 * n);
        let mut codes = vec![0i8; n_tok * n];
        let mut xh = vec![0.0f32; n_tok * n];
        encode(&t, &x, &mut codes, &mut []);
        decode(&t, &codes, &[], &mut xh);
        let sq = |f: &dyn Fn(usize, usize) -> f32| -> f64 {
            (0..n_tok)
                .map(|r| {
                    (0..n)
                        .map(|i| f64::from(f(r, i) - x[r * n + i]).powi(2))
                        .sum::<f64>()
                })
                .sum()
        };
        let transformed = sq(&|r, i| xh[r * n + i]);
        let sigma: Vec<f32> = (0..n)
            .map(|i| {
                ((0..n_tok)
                    .map(|r| (x[r * n + i] - t.mu[i]).powi(2))
                    .sum::<f32>()
                    / n_tok as f32)
                    .sqrt()
            })
            .collect();
        let plain = sq(&|r, i| {
            let step = GAUSS_STEP[2] * sigma[i];
            let q = ((x[r * n + i] - t.mu[i]) / step).floor().clamp(-2.0, 1.0);
            (q + 0.5) * step + t.mu[i]
        });
        assert!(
            transformed <= plain,
            "transformed {transformed} vs plain {plain}"
        );
    }

    #[test]
    fn fit_bits_uniform_assigns_clamped_constant_width() {
        let mut t = Table::new(8, false);
        t.sigma = vec![10.0, 5.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.01];
        fit_bits_uniform(&mut t, 4.0);
        assert_eq!(t.bits, vec![4; 8]);
        assert!((t.step[0] - GAUSS_STEP[4] * 10.0).abs() < 1e-6);
        fit_bits_uniform(&mut t, 2.5);
        assert_eq!(t.bits, vec![2; 8]);
        fit_bits_uniform(&mut t, 3.5);
        assert_eq!(t.bits, vec![4; 8]);
        fit_bits_uniform(&mut t, 12.0);
        assert_eq!(t.bits, vec![8; 8]);
        fit_bits_uniform(&mut t, -1.0);
        assert_eq!(t.bits, vec![0; 8]);
    }
}
