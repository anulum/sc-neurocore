// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Granger causality and directed connectivity measures

use nalgebra::{Cholesky, Complex, DMatrix, DVector, SymmetricEigen};
use rayon::prelude::*;
use std::f64::consts::PI;

use super::basic::bin_spike_train;

/// Added to the diagonal of the normal equations, so that regressors that repeat each other have a
/// solution.
const RIDGE: f64 = 1e-8;

/// Share of the square of a regressor below which the regressors before it explain it: what is left
/// of it is rounding.
const COLLINEAR: f64 = 1e-12;

// ── Structured linear algebra (nalgebra-backed) ─────────────────────

/// Solve the normal equations `S X = B` with `S = XᵀX + εI`. `S` is n×n with a positive diagonal, `B`
/// and the returned `X` are n×m, all row-major.
///
/// The regressors are scaled to the same size, and a Cholesky factorisation gives the solution. With
/// regressors that repeat each other and large counts the ridge is lost in rounding and there is no
/// single solution. Then it is the smallest one that explains as much: the combinations of the scaled
/// regressors that vanish get no weight.
fn solve_spd(s: &[f64], b: &[f64], n: usize, m: usize) -> Vec<f64> {
    let size: Vec<f64> = (0..n).map(|i| s[i * n + i].sqrt()).collect();
    let s_mat = DMatrix::from_fn(n, n, |i, j| s[i * n + j] / (size[i] * size[j]));
    let b_mat = DMatrix::from_fn(n, m, |i, j| b[i * m + j] / size[i]);
    let factors = Cholesky::new(s_mat.clone()).filter(|factors| {
        let pivots = factors.l_dirty().diagonal();
        pivots.iter().all(|pivot| pivot * pivot > COLLINEAR)
    });
    let solution = match factors {
        Some(factors) => factors.solve(&b_mat),
        None => {
            let eigen = SymmetricEigen::new(s_mat);
            let mut weights = eigen.eigenvectors.transpose() * b_mat;
            for (mut row, &value) in weights.row_iter_mut().zip(eigen.eigenvalues.iter()) {
                row.scale_mut(if value > COLLINEAR { 1.0 / value } else { 0.0 });
            }
            eigen.eigenvectors * weights
        }
    };
    let elements = (0..n).flat_map(|i| (0..m).map(move |j| (i, j)));
    elements.map(|(i, j)| solution[(i, j)] / size[i]).collect()
}

/// Build the multivariate-autoregressive spectral matrix
/// `A(f) = I − Σ_{k=0}^{order−1} A_{k+1} · e^{−i2πf(k+1)}` at normalised
/// frequency `f ∈ [0, 0.5]`, from the row-major VAR coefficient stack `beta`
/// ((order·d) × d). Block `k` is transposed on the fly:
/// `coeff_block.T[i, j] = beta[k·d + j, i]`. `A(f)` is a general complex,
/// non-Hermitian matrix.
fn spectral_matrix(beta: &[f64], d: usize, order: usize, f: f64) -> DMatrix<Complex<f64>> {
    let mut a_f = DMatrix::<Complex<f64>>::identity(d, d);
    for k in 0..order {
        let angle = -2.0 * PI * f * (k + 1) as f64;
        let exp_val = Complex::new(angle.cos(), angle.sin());
        for i in 0..d {
            for j in 0..d {
                let coeff = beta[(k * d + j) * d + i];
                a_f[(i, j)] -= Complex::new(coeff, 0.0) * exp_val;
            }
        }
    }
    a_f
}

/// The transfer function `H(f) = A(f)⁻¹` without the division by the determinant.
///
/// Every element misses the same factor. In this form it has a limit where `A(f)` is singular, at
/// the frequency of an undamped rhythm.
fn scaled_transfer(a_f: DMatrix<Complex<f64>>) -> DMatrix<Complex<f64>> {
    let d = a_f.nrows();
    let svd = a_f.svd(true, true);
    let (Some(left), Some(right)) = (svd.u, svd.v_t) else {
        return DMatrix::zeros(d, d);
    };
    let largest = svd.singular_values.max();
    let size = |k: usize| svd.singular_values[k] / largest;
    let others = DVector::from_fn(d, |k, _| {
        let product: f64 = (0..d).filter(|&other| other != k).map(size).product();
        Complex::new(product, 0.0)
    });
    right.adjoint() * DMatrix::from_diagonal(&others) * left.adjoint()
}

/// `n_freqs` frequencies from 0 to half a cycle per bin.
fn frequencies(n_freqs: usize) -> impl Iterator<Item = f64> {
    let step = 0.5 / n_freqs.saturating_sub(1).max(1) as f64;
    (0..n_freqs).map(move |k| k as f64 * step)
}

// ── VAR model ───────────────────────────────────────────────────────

/// The spike counts of a train per bin.
fn binned(train: &[i32], bin_size: usize) -> Vec<f64> {
    bin_spike_train(train, bin_size)
        .iter()
        .map(|&count| count as f64)
        .collect()
}

/// The spike counts of all trains, as many bins of each as the shortest one has.
fn binned_population(trains: &[&[i32]], bin_size: usize) -> Vec<Vec<f64>> {
    let mut population: Vec<_> = trains.iter().map(|train| binned(train, bin_size)).collect();
    let bins = population.iter().map(Vec::len).min().unwrap_or(0);
    population
        .iter_mut()
        .for_each(|counts| counts.truncate(bins));
    population
}

/// Subtract the mean of a series.
pub(super) fn centred(series: &[f64]) -> Vec<f64> {
    let mean = series.iter().sum::<f64>() / series.len() as f64;
    series.iter().map(|value| value - mean).collect()
}

/// The regressors for every bin from `order` on, one column each: 1, then every series one bin
/// back, then every series two bins back and so on.
///
/// The constant takes up what the means of these bins differ from the means of the series.
fn history(series: &[Vec<f64>], order: usize) -> Vec<Vec<f64>> {
    let n = series[0].len();
    let past = (1..=order).flat_map(|lag| {
        series
            .iter()
            .map(move |one| one[order - lag..n - lag].to_vec())
    });
    std::iter::once(vec![1.0; n - order]).chain(past).collect()
}

/// Fit a VAR(order) model of the deviations from the means: with its mean a series would predict
/// another one just by having a mean.
///
/// Returns (beta [order*d × d, row-major], sigma [d×d, row-major]). A recording that is too short
/// for any fit gives the model without a past.
fn var_coefficients(trains_binned: &[Vec<f64>], order: usize) -> (Vec<f64>, Vec<f64>) {
    let d = trains_binned.len();
    let t = if d > 0 { trains_binned[0].len() } else { 0 };
    if t <= order + 1 || d == 0 {
        return (vec![0.0; order * d * d], identity_flat(d));
    }
    let n_pts = t - order;
    let series: Vec<Vec<f64>> = trains_binned.iter().map(|one| centred(one)).collect();
    let x_cols_data = history(&series, order);
    let x_cols = x_cols_data.len();
    let y_cols: Vec<&[f64]> = series.iter().map(|one| &one[order..]).collect();

    // X^T X + reg
    let mut xtx = vec![0.0_f64; x_cols * x_cols];
    xtx.par_chunks_exact_mut(x_cols)
        .enumerate()
        .for_each(|(i, row)| {
            for j in 0..=i {
                let dot = crate::simd::dot_f64_dispatch(&x_cols_data[i], &x_cols_data[j]);
                row[j] = dot + if i == j { RIDGE } else { 0.0 };
            }
        });
    // Mirror the matrix (serial, small overhead)
    for i in 0..x_cols {
        for j in (i + 1)..x_cols {
            xtx[i * x_cols + j] = xtx[j * x_cols + i];
        }
    }

    // X^T Y
    let mut xty = vec![0.0_f64; x_cols * d];
    xty.par_chunks_exact_mut(d)
        .enumerate()
        .for_each(|(i, row)| {
            for j in 0..d {
                row[j] = crate::simd::dot_f64_dispatch(&x_cols_data[i], y_cols[j]);
            }
        });

    // beta = (X^T X)^{-1} X^T Y — SPD normal equations via Cholesky
    let mut beta = solve_spd(&xtx, &xty, x_cols, d);

    // Residuals Sigma = (1/N) (Y - X beta)^T (Y - X beta)
    let mut sigma = vec![0.0_f64; d * d];

    // Precompute residuals: res_cols = y_cols - X_cols * beta (parallel)
    let res_cols: Vec<Vec<f64>> = (0..d)
        .into_par_iter()
        .map(|j| {
            let mut res = vec![0.0_f64; n_pts];
            for p in 0..n_pts {
                let mut r = y_cols[j][p];
                for c in 0..x_cols {
                    r -= x_cols_data[c][p] * beta[c * d + j];
                }
                res[p] = r;
            }
            res
        })
        .collect();

    for i in 0..d {
        for j in 0..=i {
            let dot = crate::simd::dot_f64_dispatch(&res_cols[i], &res_cols[j]);
            let val = dot / n_pts as f64;
            sigma[i * d + j] = val;
            sigma[j * d + i] = val;
        }
    }

    // The first row holds the constants.
    (beta.split_off(d), sigma)
}

fn identity_flat(d: usize) -> Vec<f64> {
    let mut m = vec![0.0_f64; d * d];
    for i in 0..d {
        m[i * d + i] = 1.0;
    }
    m
}

/// Sum of the squared errors of a least-squares fit of `y` with the columns `x`.
fn sse_ols(x: &[Vec<f64>], y: &[f64]) -> f64 {
    let x_cols = x.len();
    let mut xtx = vec![0.0_f64; x_cols * x_cols];
    for i in 0..x_cols {
        for j in 0..=i {
            let dot = crate::simd::dot_f64_dispatch(&x[i], &x[j]);
            xtx[i * x_cols + j] = dot;
            xtx[j * x_cols + i] = dot;
        }
        xtx[i * x_cols + i] += RIDGE;
    }
    let xty: Vec<f64> = x
        .iter()
        .map(|column| crate::simd::dot_f64_dispatch(column, y))
        .collect();
    let beta = solve_spd(&xtx, &xty, x_cols, 1);
    y.iter()
        .enumerate()
        .map(|(p, value)| {
            let predicted: f64 = x.iter().zip(&beta).map(|(column, b)| column[p] * b).sum();
            (value - predicted).powi(2)
        })
        .sum()
}

/// `ln` of the ratio of the errors for the first known series without and with the source.
fn granger(known: &[Vec<f64>], source: &[f64], order: usize) -> f64 {
    let all = || known.iter().map(Vec::as_slice).chain([source]);
    let n = all().map(<[f64]>::len).min().unwrap_or(0);
    let unknowns = order.saturating_mul(known.len() + 1).saturating_add(1);
    if n.saturating_sub(order) <= unknowns {
        return 0.0; // no more bins than unknowns
    }
    let series: Vec<Vec<f64>> = all().map(|one| centred(&one[..n])).collect();
    let y = &series[0][order..];
    let without = sse_ols(&history(&series[..known.len()], order), y);
    if without <= 1e-12 * y.iter().map(|value| value * value).sum::<f64>() {
        return 0.0; // the past of the known series explains everything
    }
    (without / sse_ols(&history(&series, order), y).max(1e-30)).ln()
}

// ── Public API ──────────────────────────────────────────────────────

/// Pairwise Granger causality (Granger 1969).
///
/// `ln(error without the source / error with it)` of two regressions with a constant. Of
/// independent trains it is about `order` divided by the number of bins. It is 0 when there are not
/// more bins than coefficients, and when the past of the target explains the target.
pub fn pairwise_granger_causality(
    source: &[i32],
    target: &[i32],
    bin_size: usize,
    order: usize,
) -> f64 {
    let known = [binned(target, bin_size)];
    granger(&known, &binned(source, bin_size), order)
}

/// Granger causality that a third train does not explain (Geweke 1984).
///
/// The past of the condition stands in both regressions; otherwise as
/// [`pairwise_granger_causality`].
pub fn conditional_granger_causality(
    source: &[i32],
    target: &[i32],
    condition: &[i32],
    bin_size: usize,
    order: usize,
) -> f64 {
    let known = [binned(target, bin_size), binned(condition, bin_size)];
    granger(&known, &binned(source, bin_size), order)
}

/// Granger causality between every two trains by frequency (Geweke 1982).
///
/// Every pair gets a model of its own, so a third train that drives both of them shows as a
/// causality between them. The mean over the frequencies from 0 to half a cycle per bin is the
/// pairwise causality, up to the number of past bins that the target alone would need.
///
/// Returns (target × source × frequency) as flat Vec, row-major, 0 on the diagonal, and the number
/// of trains.
pub fn spectral_granger_causality(
    trains: &[&[i32]],
    bin_size: usize,
    order: usize,
    n_freqs: usize,
) -> (Vec<f64>, usize) {
    let population = binned_population(trains, bin_size);
    let d = population.len();
    let mut gc = vec![0.0_f64; d * d * n_freqs];
    for i in 0..d {
        for j in (i + 1)..d {
            let pair = [population[i].clone(), population[j].clone()];
            let (beta, sigma) = var_coefficients(&pair, order);
            for (fi, f) in frequencies(n_freqs).enumerate() {
                let a_f = spectral_matrix(&beta, 2, order, f);
                gc[(i * d + j) * n_freqs + fi] = spectral_influence(&a_f, &sigma, 0);
                gc[(j * d + i) * n_freqs + fi] = spectral_influence(&a_f, &sigma, 1);
            }
        }
    }
    (gc, d)
}

/// Causality from the other series of a pair to `target` at the frequency of `a_f`.
///
/// The transfer function is the adjugate of `A(f)` divided by its determinant, which cancels.
fn spectral_influence(a_f: &DMatrix<Complex<f64>>, sigma: &[f64], target: usize) -> f64 {
    let source = 1 - target;
    let noise = sigma[target * 2 + target];
    if noise <= 0.0 {
        return 0.0;
    }
    // The part of the source noise that the target noise does not already hold.
    let shared = sigma[target * 2 + source] / noise;
    let free = sigma[source * 2 + source] - shared * sigma[target * 2 + source];
    let transfer = -a_f[(target, source)];
    let own = noise * (a_f[(source, source)] + transfer * shared).norm_sqr();
    let influence = free.max(0.0) * transfer.norm_sqr();
    if influence > 0.0 {
        (influence / own.max(1e-30 * influence)).ln_1p()
    } else {
        0.0
    }
}

/// Partial directed coherence (Baccala & Sameshima 2001).
///
/// `|A_ij(f)|` divided by the norm of its column, for frequencies from 0 to half a cycle per bin.
/// Returns (target × source × frequency) as flat Vec and the number of trains.
pub fn partial_directed_coherence(
    trains: &[&[i32]],
    bin_size: usize,
    order: usize,
    n_freqs: usize,
) -> (Vec<f64>, usize) {
    let population = binned_population(trains, bin_size);
    let d = population.len();
    let (beta, _) = var_coefficients(&population, order);

    let mut pdc = vec![0.0_f64; d * d * n_freqs];

    for (fi, f) in frequencies(n_freqs).enumerate() {
        let a_f = spectral_matrix(&beta, d, order, f);

        for j in 0..d {
            let norm: f64 = (0..d).map(|i| a_f[(i, j)].norm_sqr()).sum::<f64>().sqrt();
            if norm > 0.0 {
                for i in 0..d {
                    pdc[(i * d + j) * n_freqs + fi] = a_f[(i, j)].norm() / norm;
                }
            }
        }
    }
    (pdc, d)
}

/// Directed transfer function (Kaminski & Blinowska 1991).
///
/// `|H_ij(f)|` with `H = A⁻¹`, divided by the norm of its row, for frequencies from 0 to half a
/// cycle per bin. The square is the share of the power that the paper calls gamma squared.
/// Returns (target × source × frequency) as flat Vec and the number of trains.
pub fn directed_transfer_function(
    trains: &[&[i32]],
    bin_size: usize,
    order: usize,
    n_freqs: usize,
) -> (Vec<f64>, usize) {
    let population = binned_population(trains, bin_size);
    let d = population.len();
    let (beta, _) = var_coefficients(&population, order);

    let mut dtf = vec![0.0_f64; d * d * n_freqs];

    for (fi, f) in frequencies(n_freqs).enumerate() {
        let h = scaled_transfer(spectral_matrix(&beta, d, order, f));

        for i in 0..d {
            let norm: f64 = (0..d).map(|j| h[(i, j)].norm_sqr()).sum::<f64>().sqrt();
            if norm > 0.0 {
                for j in 0..d {
                    dtf[(i * d + j) * n_freqs + fi] = h[(i, j)].norm() / norm;
                }
            }
        }
    }
    (dtf, d)
}

#[cfg(test)]
mod tests {
    //! The first process is `x[t] = y[t-1] / 2 + a[t]`, `y[t] = b[t]` with noises of variance 1 and
    //! the covariance 1/2. Without `y` the series `x` is a moving average of order one whose
    //! innovations have the variance `1 / (4 theta)` with `theta^2 - 5 theta + 1 = 0`, so its values
    //! follow by hand. Series are stored in thousandths, as counts.
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, Poisson, StandardNormal};

    const BINS: usize = 100_000;

    fn close(got: f64, wanted: f64, tolerance: f64) {
        let off = (got - wanted).abs();
        assert!(off < tolerance, "{got} is not {wanted}");
    }

    /// Independent normal series of variance 1.
    fn noise<const N: usize>(seed: u64) -> [Vec<f64>; N] {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        std::array::from_fn(|_| (0..BINS).map(|_| StandardNormal.sample(&mut rng)).collect())
    }

    fn counts(series: &[f64], mean: f64) -> Vec<i32> {
        series
            .iter()
            .map(|value| ((value + mean) * 1000.0).round() as i32)
            .collect()
    }

    /// The driven series and its driver, both with a mean far from zero.
    fn driven() -> [Vec<i32>; 2] {
        let [driver, own] = noise::<2>(1);
        let x: Vec<f64> = (0..BINS)
            .map(|t| {
                let before = if t > 0 { driver[t - 1] } else { 0.0 };
                before / 2.0 + driver[t] / 2.0 + 0.75_f64.sqrt() * own[t]
            })
            .collect();
        [counts(&x, 7.0), counts(&driver, 3.0)]
    }

    // ── structured linear algebra helpers ───────────────────────────

    #[test]
    fn test_solve_spd_identity() {
        // I x = b → x = b
        let a = vec![1.0, 0.0, 0.0, 1.0];
        let b = vec![3.0, 7.0];
        let x = solve_spd(&a, &b, 2, 1);
        assert!((x[0] - 3.0).abs() < 1e-10);
        assert!((x[1] - 7.0).abs() < 1e-10);
    }

    #[test]
    fn test_solve_spd_2x2() {
        // [2 1; 1 3] x = [5; 10] → x = [1, 3]  (matrix is SPD)
        let a = vec![2.0, 1.0, 1.0, 3.0];
        let b = vec![5.0, 10.0];
        let x = solve_spd(&a, &b, 2, 1);
        assert!((x[0] - 1.0).abs() < 1e-10);
        assert!((x[1] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_solve_spd_multi_rhs() {
        // diag(2, 4) X = [[2, 4]; [4, 8]] → X = [[1, 2]; [1, 2]] (row-major)
        let a = vec![2.0, 0.0, 0.0, 4.0];
        let b = vec![2.0, 4.0, 4.0, 8.0];
        let x = solve_spd(&a, &b, 2, 2);
        assert!((x[0] - 1.0).abs() < 1e-10); // X[0,0]
        assert!((x[1] - 2.0).abs() < 1e-10); // X[0,1]
        assert!((x[2] - 1.0).abs() < 1e-10); // X[1,0]
        assert!((x[3] - 2.0).abs() < 1e-10); // X[1,1]
    }

    /// A regressor and its double explain a target together. Of all weights with `2 a + b = 2` the
    /// smallest, for regressors of the same size, share the target evenly: 1/2 and 1.
    #[test]
    fn regressors_that_repeat_each_other_share_the_target() {
        let x = solve_spd(&[4.0, 2.0, 2.0, 1.0], &[4.0, 2.0], 2, 1);
        close(x[0], 0.5, 1e-12);
        close(x[1], 1.0, 1e-12);
    }

    #[test]
    fn test_spectral_matrix_dc_zero_beta() {
        // f = 0 (exp = 1) with zero VAR coefficients → A(0) = I.
        let beta = vec![0.0_f64; 2 * 2 * 2]; // order = 2, d = 2
        let a = spectral_matrix(&beta, 2, 2, 0.0);
        assert!((a[(0, 0)].re - 1.0).abs() < 1e-12);
        assert!((a[(1, 1)].re - 1.0).abs() < 1e-12);
        assert!(a[(0, 1)].norm() < 1e-12);
        assert!(a[(1, 0)].norm() < 1e-12);
    }

    #[test]
    fn frequencies_run_from_zero_to_half_a_cycle() {
        assert_eq!(frequencies(3).collect::<Vec<_>>(), [0.0, 0.25, 0.5]);
        assert_eq!(frequencies(1).collect::<Vec<_>>(), [0.0]);
        assert_eq!(frequencies(0).count(), 0);
    }

    /// `[[2, 1], [0, 4]]` has the inverse `[[4, -1], [0, 2]] / 8`; `[[1, 1], [1, 1]]` has none, but
    /// its adjugate `[[1, -1], [-1, 1]]` is the limit.
    #[test]
    fn the_transfer_function_is_the_inverse_up_to_a_factor() {
        for (matrix, adjugate) in [
            ([2.0, 1.0, 0.0, 4.0], [4.0, -1.0, 0.0, 2.0]),
            ([1.0, 1.0, 1.0, 1.0], [1.0, -1.0, -1.0, 1.0]),
        ] {
            let a = DMatrix::from_row_slice(2, 2, &matrix.map(|v| Complex::new(v, 0.0)));
            let h = scaled_transfer(a);
            let factor = h[(0, 0)] / adjugate[0];
            assert!(factor.norm() > 0.1);
            for (k, wanted) in adjugate.into_iter().enumerate() {
                close((h[(k / 2, k % 2)] / factor - wanted).norm(), 0.0, 1e-12);
            }
        }
    }

    // ── causality in time ───────────────────────────────────────────

    /// The driver explains the known share of the variance and the driven series nothing. The
    /// standard error of the first value is about `2 sqrt(0.18 / BINS)`, less than 0.003.
    #[test]
    fn pairwise_causality_has_its_exact_value() {
        let [x, y] = driven();
        let theta = (5.0 - 21.0_f64.sqrt()) / 2.0;
        let wanted = (0.25 / theta).ln();
        close(pairwise_granger_causality(&y, &x, 1, 5), wanted, 0.01);
        close(pairwise_granger_causality(&x, &y, 1, 5), 0.0, 1e-3);
    }

    /// In the chain u to w to v the source halves the variance 3 to 2 only while w is unknown.
    #[test]
    fn a_relay_explains_the_causality_of_its_source() {
        let [u, mut w, mut v] = noise::<3>(2);
        (1..BINS).for_each(|t| w[t] += u[t - 1]);
        (1..BINS).for_each(|t| v[t] += w[t - 1]);
        let [u, w, v] = [u, w, v].map(|series| counts(&series, 4.0));
        close(pairwise_granger_causality(&u, &v, 1, 3), 1.5_f64.ln(), 0.01);
        close(conditional_granger_causality(&u, &v, &w, 1, 3), 0.0, 1e-3);
        let direct = conditional_granger_causality(&w, &v, &u, 1, 3);
        close(direct, 2.0_f64.ln(), 0.015);
    }

    /// A train without a change holds no information, although it stands in for a constant.
    #[test]
    fn a_constant_train_is_no_cause() {
        let target = [2, 0, 3, 1, 2, 0, 1, 3, 2, 1];
        close(
            pairwise_granger_causality(&[1; 10], &target, 1, 1),
            0.0,
            1e-12,
        );
        let constant = conditional_granger_causality(&[1; 10], &target, &[0; 10], 1, 1);
        close(constant, 0.0, 1e-12);
    }

    /// A fit through every point would look like a perfect cause.
    #[test]
    fn a_model_with_more_unknowns_than_bins_gives_zero() {
        let [source, target, other] = noise::<3>(5).map(|series| counts(&series[..16], 0.0));
        assert_eq!(pairwise_granger_causality(&source, &target, 1, 5), 0.0);
        assert!(pairwise_granger_causality(&source, &target, 1, 4) > 0.0);
        let conditional = |order| conditional_granger_causality(&source, &target, &other, 1, order);
        assert_eq!(conditional(4), 0.0);
        assert!(conditional(3) > 0.0);
        assert_eq!(
            pairwise_granger_causality(&source, &target, 1, usize::MAX),
            0.0
        );
        assert_eq!(pairwise_granger_causality(&[], &target, 1, 1), 0.0);
    }

    /// A regular train leaves no error that a source could make smaller.
    #[test]
    fn a_target_that_explains_itself_has_no_cause() {
        let regular: Vec<i32> = (0..100).map(|t| (t + 1) % 2).collect();
        let [source] = noise::<1>(6).map(|series| counts(&series[..100], 0.0));
        assert_eq!(pairwise_granger_causality(&source, &regular, 1, 2), 0.0);
    }

    /// The past of the target is in both regressions, so a copy of it adds nothing. With values this
    /// large the ridge is lost in rounding.
    #[test]
    fn a_train_is_no_cause_of_itself() {
        let [mut series] = noise::<1>(7);
        (1..BINS).for_each(|t| series[t] += 0.9 * series[t - 1]);
        let train = counts(&series, 0.0);
        close(pairwise_granger_causality(&train, &train, 1, 5), 0.0, 1e-9);
    }

    // ── causality by frequency ──────────────────────────────────────

    /// At f the driver adds `ln(p / (p - 3/16))` with the power `p = 5/4 + cos(2 pi f) / 2`. By
    /// Geweke's theorem the mean over the frequencies is the causality in time.
    #[test]
    fn spectral_causality_has_its_exact_values() {
        let [x, y] = driven();
        let n_freqs = 129;
        let (gc, d) = spectral_granger_causality(&[&x, &y], 1, 5, n_freqs);
        assert_eq!((d, gc.len()), (2, 4 * n_freqs));
        let (own, others) = gc.split_at(n_freqs);
        for (f, &got) in frequencies(n_freqs).zip(others) {
            let power = 1.25 + 0.5 * (2.0 * PI * f).cos();
            close(got, (power / (power - 0.1875)).ln(), 0.03);
        }
        for &got in own.iter().chain(&gc[3 * n_freqs..]) {
            assert_eq!(got, 0.0);
        }
        for &got in &gc[2 * n_freqs..3 * n_freqs] {
            close(got, 0.0, 2e-3);
        }
        let ends = (others[0] + others[n_freqs - 1]) / 2.0;
        let inner: f64 = others[1..n_freqs - 1].iter().sum();
        let mean = (ends + inner) / (n_freqs - 1) as f64;
        close(mean, pairwise_granger_causality(&y, &x, 1, 5), 1e-5);
    }

    /// The coefficients `[[1/2, 2/5], [0, 1/2]]` give both measures by hand at every frequency.
    #[test]
    fn directed_measures_have_their_exact_values() {
        let [mut x, mut y] = noise::<2>(3);
        for t in 1..BINS {
            y[t] += 0.5 * y[t - 1];
            x[t] += 0.5 * x[t - 1] + 0.4 * y[t - 1];
        }
        let (x, y) = (counts(&x, 5.0), counts(&y, -2.0));
        for measure in [partial_directed_coherence, directed_transfer_function] {
            let (values, d) = measure(&[&x, &y], 1, 1, 3);
            assert_eq!((d, values.len()), (2, 12));
            for (k, own_squared) in [0.25, 1.25, 2.25].into_iter().enumerate() {
                let coupling = 0.4 / (0.16_f64 + own_squared).sqrt();
                close(values[3 + k], coupling, 0.02);
                close(values[6 + k], 0.0, 0.02);
            }
        }
    }

    /// Counts of independent Poisson neurons have no causality at any frequency.
    #[test]
    fn independent_trains_with_a_mean_show_nothing() {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let poisson = Poisson::new(2.0).unwrap();
        let trains: [Vec<i32>; 3] = std::array::from_fn(|_| {
            (0..20_000)
                .map(|_| {
                    let count: f64 = poisson.sample(&mut rng);
                    count as i32
                })
                .collect()
        });
        let trains = trains.each_ref().map(Vec::as_slice);
        // Of the order of `order / bins`.
        assert!(pairwise_granger_causality(trains[0], trains[1], 1, 5) < 2e-3);
        let largest = |values: &[f64]| {
            let off = (0..9).filter(|pair| pair % 4 != 0);
            off.flat_map(|pair| values[pair * 64..(pair + 1) * 64].to_vec())
                .fold(0.0, f64::max)
        };
        assert!(largest(&spectral_granger_causality(&trains, 1, 5, 64).0) < 0.01);
        assert!(largest(&partial_directed_coherence(&trains, 1, 5, 64).0) < 0.1);
        assert!(largest(&directed_transfer_function(&trains, 1, 5, 64).0) < 0.1);
    }

    /// Where `A(f)` is singular the rows still have the norm 1.
    #[test]
    fn an_undamped_rhythm_keeps_a_transfer_function() {
        let up: Vec<i32> = (0..400).collect();
        let down: Vec<i32> = (0..400).rev().collect();
        let (dtf, _) = directed_transfer_function(&[&up, &down], 1, 1, 2);
        for k in 0..2 {
            for row in 0..2 {
                let norm = dtf[row * 4 + k].powi(2) + dtf[row * 4 + 2 + k].powi(2);
                close(norm, 1.0, 1e-9);
            }
        }
    }

    /// A recording that is too short for a fit gives the model without a past.
    #[test]
    fn a_short_recording_has_no_influence_between_trains() {
        let (a, b) = ([1, 0, 2, 1], [0, 1, 1, 3]);
        let (gc, _) = spectral_granger_causality(&[&a, &b], 1, 3, 2);
        assert_eq!(gc, [0.0; 8]);
        for measure in [partial_directed_coherence, directed_transfer_function] {
            let (values, _) = measure(&[&a, &b], 1, 3, 2);
            assert_eq!(values, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        }
    }

    // ── var_coefficients ────────────────────────────────────────────

    #[test]
    fn test_var_too_short() {
        let trains = vec![vec![1.0, 2.0]];
        let (beta, sigma) = var_coefficients(&trains, 5);
        assert!(beta.iter().all(|&v| v == 0.0), "too short → zero beta");
        assert!((sigma[0] - 1.0).abs() < 1e-10, "identity sigma");
    }
}
