// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Dimensionality reduction for spike train populations

use super::basic;
use nalgebra::{DMatrix, SymmetricEigen};

// ── linear-algebra helpers ──────────────────────────────────────────

/// Descending eigenvalues and eigenvectors of a symmetric matrix `a` (row-major
/// `n × n`). The entry of largest magnitude is positive in every eigenvector, since
/// the sign is not determined otherwise. Eigenvectors are returned row-major
/// (`vecs[row * n + col]`).
fn symmetric_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let se = SymmetricEigen::new(DMatrix::<f64>::from_row_slice(n, n, a));
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| se.eigenvalues[j].total_cmp(&se.eigenvalues[i]));

    let vals: Vec<f64> = idx.iter().map(|&i| se.eigenvalues[i]).collect();
    let mut vecs = vec![0.0f64; n * n];
    for (new_col, &old_col) in idx.iter().enumerate() {
        // Sign convention: make the largest-magnitude entry positive.
        let mut pivot = 0usize;
        let mut max_abs = 0.0f64;
        for r in 0..n {
            let v = se.eigenvectors[(r, old_col)].abs();
            if v > max_abs {
                max_abs = v;
                pivot = r;
            }
        }
        let sign = if se.eigenvectors[(pivot, old_col)] < 0.0 {
            -1.0
        } else {
            1.0
        };
        for r in 0..n {
            vecs[r * n + new_col] = sign * se.eigenvectors[(r, old_col)];
        }
    }
    (vals, vecs)
}

/// Solve the SPD system `A X = B` via Cholesky. `a` is row-major `n × n`, `b` is
/// row-major `n × k`; returns `X` row-major `n × k`. `A` is never inverted.
fn spd_solve(a: &[f64], n: usize, b: &[f64], k: usize) -> Vec<f64> {
    let chol = DMatrix::<f64>::from_row_slice(n, n, a)
        .cholesky()
        .expect("factor-analysis system must be symmetric positive-definite");
    let solved = chol.solve(&DMatrix::<f64>::from_row_slice(n, k, b));
    let mut out = vec![0.0f64; n * k];
    for i in 0..n {
        for j in 0..k {
            out[i * k + j] = solved[(i, j)];
        }
    }
    out
}

/// SPD inverse via Cholesky (the posterior covariance `M⁻¹` of the factors).
fn spd_inverse(a: &[f64], n: usize) -> Vec<f64> {
    let inv = DMatrix::<f64>::from_row_slice(n, n, a)
        .cholesky()
        .expect("factor-analysis system must be symmetric positive-definite")
        .inverse();
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = inv[(i, j)];
        }
    }
    out
}

// ── centred-matrix cores ────────────────────────────────────────────

/// PCA of a mean-centred matrix `mat` (`d × t`, row-major).
/// Returns `(projected [nc × t], explained_variance_ratio [nc])`.
pub fn pca_from_centered(
    mat: &[f64],
    d: usize,
    t: usize,
    n_components: usize,
) -> (Vec<f64>, Vec<f64>) {
    let denom = t.saturating_sub(1).max(1) as f64;
    let mut cov = vec![0.0f64; d * d];
    for i in 0..d {
        for j in i..d {
            let mut s = 0.0;
            for k in 0..t {
                s += mat[i * t + k] * mat[j * t + k];
            }
            s /= denom;
            cov[i * d + j] = s;
            cov[j * d + i] = s;
        }
    }
    let (eigvals, eigvecs) = symmetric_eigen(&cov, d);
    let nc = n_components.min(d);
    let total: f64 = eigvals.iter().sum();
    let explained: Vec<f64> = eigvals[..nc]
        .iter()
        .map(|&v| if total > 0.0 { v / total } else { v })
        .collect();
    let mut projected = vec![0.0f64; nc * t];
    for c in 0..nc {
        for tt in 0..t {
            let mut s = 0.0;
            for i in 0..d {
                s += eigvecs[i * d + c] * mat[i * t + tt];
            }
            projected[c * t + tt] = s;
        }
    }
    (projected, explained)
}

/// Demixed PCA (Kobak et al. 2016, doi:10.7554/eLife.10989) of the condition-dependent
/// part of `data`, an array `n_neurons × n_cond × t` (row-major) centred for every neuron.
///
/// With `X_c = X - mean over conditions` and `A = X_c X⁺` the components are the leading
/// eigenvectors `F` of `A X (A X)' = X_c X' (X X')⁺ X X_c'` and the projections are
/// `D X = F' A X`. Directions of `X` with less than 1e-10 of the largest variance do not
/// enter the pseudoinverse. Returns the projections `[nc × n_cond × t]` and the explained
/// variance `(|X|² - |X - f d X|²) / |X|²` of every component.
pub fn demixed_from_centered(
    data: &[f64],
    n_neurons: usize,
    n_cond: usize,
    t: usize,
    n_components: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = n_neurons;
    let x = DMatrix::<f64>::from_row_slice(n, n_cond * t, data);
    let mut x_cond = x.clone();
    for i in 0..n {
        for tt in 0..t {
            let shared = (0..n_cond).map(|c| x[(i, c * t + tt)]).sum::<f64>() / n_cond as f64;
            for c in 0..n_cond {
                x_cond[(i, c * t + tt)] -= shared;
            }
        }
    }
    let gram = &x * x.transpose();
    let cross = &x_cond * x.transpose();

    let (vals, vecs) = eigen_columns(&gram);
    let mut regression = DMatrix::<f64>::zeros(n, n);
    for (k, &value) in vals.iter().enumerate() {
        if value > 1e-10 * vals[0] {
            let direction = vecs.column(k);
            regression += (&cross * direction) * direction.transpose() / value;
        }
    }
    let (_, fitted) = eigen_columns(&(&regression * cross.transpose()));
    let nc = n_components.min(n);
    let encoder = fitted.columns(0, nc);
    let decoder = encoder.transpose() * &regression;

    let decoder_gram = &decoder * &gram;
    let total = gram.trace();
    let explained = (0..nc)
        .map(|k| {
            let along_encoder = decoder_gram.row(k).transpose().dot(&encoder.column(k));
            let captured = 2.0 * along_encoder - decoder_gram.row(k).dot(&decoder.row(k));
            if total > 0.0 {
                captured / total
            } else {
                captured
            }
        })
        .collect();
    // The transpose is column-major in (time, component), which is row-major the other way.
    let projected = (decoder * x).transpose().as_slice().to_vec();
    (projected, explained)
}

/// `symmetric_eigen` for a matrix: descending eigenvalues and their column vectors.
fn eigen_columns(a: &DMatrix<f64>) -> (Vec<f64>, DMatrix<f64>) {
    let n = a.nrows();
    let symmetric = (a + a.transpose()) * 0.5;
    let (vals, vecs) = symmetric_eigen(symmetric.as_slice(), n);
    (vals, DMatrix::from_row_slice(n, n, &vecs))
}

/// Factor analysis of a mean-centred matrix `mat` (`d × t`) by expectation maximisation
/// (Rubin and Thayer 1982, doi:10.1007/BF02293851), with the steps of Ghahramani and
/// Hinton (1996), technical report CRG-TR-96-1, equations 4 to 6.
///
/// The loadings start from the leading eigenvectors of the sample covariance times the
/// square roots of their eigenvalues. The posterior covariance `M⁻¹` of the factors is the
/// same in all bins and enters `E[zzᵀ]` once. The variances are kept at 1e-6 or above.
/// Returns `(loadings [d × nf], variances of the noise [d])`.
pub fn fa_from_centered(
    mat: &[f64],
    d: usize,
    t: usize,
    n_factors: usize,
    n_iter: usize,
) -> (Vec<f64>, Vec<f64>) {
    let tf = t as f64;
    let mut cov = vec![0.0f64; d * d];
    for i in 0..d {
        for j in i..d {
            let mut s = 0.0;
            for k in 0..t {
                s += mat[i * t + k] * mat[j * t + k];
            }
            s /= tf;
            cov[i * d + j] = s;
            cov[j * d + i] = s;
        }
    }
    let nf = n_factors.min(d);
    let (eigvals, eigvecs) = symmetric_eigen(&cov, d);
    // Deterministic PCA initialisation (sign-canon preserved by the positive scale).
    let mut loadings = vec![0.0f64; d * nf];
    for c in 0..nf {
        let scale = eigvals[c].max(0.0).sqrt();
        for i in 0..d {
            loadings[i * nf + c] = eigvecs[i * d + c] * scale;
        }
    }
    let mut psi: Vec<f64> = (0..d).map(|i| cov[i * d + i]).collect();

    for _ in 0..n_iter {
        let psi_inv: Vec<f64> = psi.iter().map(|&p| 1.0 / (p + 1e-10)).collect();

        // M = Lᵀ diag(psi_inv) L + I  (nf × nf)
        let mut m = vec![0.0f64; nf * nf];
        for a in 0..nf {
            for b in 0..nf {
                let mut s = 0.0;
                for i in 0..d {
                    s += loadings[i * nf + a] * psi_inv[i] * loadings[i * nf + b];
                }
                m[a * nf + b] = s + if a == b { 1.0 } else { 0.0 };
            }
        }
        let m_inv = spd_inverse(&m, nf);

        // beta = M⁻¹ (Lᵀ diag(psi_inv))  (nf × d)
        let mut beta = vec![0.0f64; nf * d];
        for a in 0..nf {
            for i in 0..d {
                let mut s = 0.0;
                for kk in 0..nf {
                    s += m_inv[a * nf + kk] * loadings[i * nf + kk] * psi_inv[i];
                }
                beta[a * d + i] = s;
            }
        }

        // E[z] = beta mat  (nf × t)
        let mut ez = vec![0.0f64; nf * t];
        for a in 0..nf {
            for tt in 0..t {
                let mut s = 0.0;
                for i in 0..d {
                    s += beta[a * d + i] * mat[i * t + tt];
                }
                ez[a * t + tt] = s;
            }
        }

        // E[zzᵀ] = M⁻¹ + ez ezᵀ / t  (nf × nf)
        let mut ezzt = vec![0.0f64; nf * nf];
        for a in 0..nf {
            for b in 0..nf {
                let mut s = 0.0;
                for tt in 0..t {
                    s += ez[a * t + tt] * ez[b * t + tt];
                }
                ezzt[a * nf + b] = m_inv[a * nf + b] + s / tf;
            }
        }

        // mat_ez_t = mat ezᵀ / t  (d × nf)
        let mut mat_ez_t = vec![0.0f64; d * nf];
        for i in 0..d {
            for a in 0..nf {
                let mut s = 0.0;
                for tt in 0..t {
                    s += mat[i * t + tt] * ez[a * t + tt];
                }
                mat_ez_t[i * nf + a] = s / tf;
            }
        }

        // loadings = mat_ez_t E[zzᵀ]⁻¹  via solving  E[zzᵀ] Xᵀ = mat_ez_tᵀ.
        let mut rhs = vec![0.0f64; nf * d];
        for a in 0..nf {
            for i in 0..d {
                rhs[a * d + i] = mat_ez_t[i * nf + a];
            }
        }
        let solved = spd_solve(&ezzt, nf, &rhs, d); // (nf × d) = E[zzᵀ]⁻¹ rhs
        for i in 0..d {
            for a in 0..nf {
                loadings[i * nf + a] = solved[a * d + i];
            }
        }

        // psi = diag(cov - loadings ez matᵀ / t)
        for i in 0..d {
            let mut s = 0.0;
            for tt in 0..t {
                let mut l_ez = 0.0;
                for a in 0..nf {
                    l_ez += loadings[i * nf + a] * ez[a * t + tt];
                }
                s += l_ez * mat[i * t + tt];
            }
            psi[i] = (cov[i * d + i] - s / tf).max(1e-6);
        }
    }

    (loadings, psi)
}

// ── binning wrappers (raw trains → centred matrix → core) ───────────

fn binned_centred(trains: &[&[i32]], bin_size: usize) -> (Vec<f64>, usize, usize) {
    let binned: Vec<Vec<f64>> = trains
        .iter()
        .map(|t| {
            basic::bin_spike_train(t, bin_size)
                .into_iter()
                .map(|c| c as f64)
                .collect()
        })
        .collect();
    let min_bins = binned.iter().map(|b| b.len()).min().unwrap_or(0);
    let d = trains.len();
    if min_bins == 0 {
        return (vec![], d, 0);
    }
    let mut mat = vec![0.0f64; d * min_bins];
    for i in 0..d {
        let mean: f64 = binned[i][..min_bins].iter().sum::<f64>() / min_bins as f64;
        for j in 0..min_bins {
            mat[i * min_bins + j] = binned[i][j] - mean;
        }
    }
    (mat, d, min_bins)
}

/// Principal components of the binned spike counts, one train per neuron, see
/// [`pca_from_centered`]. A single neuron is returned as its own component.
pub fn spike_train_pca(
    trains: &[&[i32]],
    n_components: usize,
    bin_size: usize,
) -> (Vec<f64>, Vec<f64>) {
    if trains.is_empty() {
        return (vec![], vec![]);
    }
    let (mat, d, min_bins) = binned_centred(trains, bin_size);
    if min_bins == 0 {
        return (vec![], vec![]);
    }
    if d < 2 {
        return (mat[..min_bins].to_vec(), vec![1.0]);
    }
    pca_from_centered(&mat, d, min_bins, n_components)
}

/// Demixed PCA of binned spike counts, see [`demixed_from_centered`].
///
/// `conditions` holds the trains of the same neurons for every condition. Conditions
/// without trains are left out; fewer than two others give empty results. Conditions with
/// different numbers of trains are an error.
pub fn demixed_pca(
    conditions: &[Vec<&[i32]>],
    n_components: usize,
    bin_size: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let conditions: Vec<_> = conditions.iter().filter(|c| !c.is_empty()).collect();
    if conditions.len() < 2 {
        return Ok((vec![], vec![]));
    }
    let d = conditions[0].len();
    if conditions.iter().any(|trains| trains.len() != d) {
        let sizes: Vec<usize> = conditions.iter().map(|trains| trains.len()).collect();
        return Err(format!(
            "every condition needs the trains of the same neurons, got {sizes:?} trains"
        ));
    }
    let binned: Vec<Vec<Vec<f64>>> = conditions
        .iter()
        .map(|trains| {
            trains
                .iter()
                .map(|train| {
                    basic::bin_spike_train(train, bin_size)
                        .into_iter()
                        .map(|count| count as f64)
                        .collect()
                })
                .collect()
        })
        .collect();
    let n_bins = binned.iter().flatten().map(Vec::len).min().unwrap_or(0);
    if n_bins == 0 {
        return Ok((vec![], vec![]));
    }
    let n_cond = binned.len();
    let mut data = Vec::with_capacity(d * n_cond * n_bins);
    for i in 0..d {
        let row: Vec<f64> = binned
            .iter()
            .flat_map(|trains| trains[i][..n_bins].iter().copied())
            .collect();
        let mean = row.iter().sum::<f64>() / row.len() as f64;
        data.extend(row.iter().map(|count| count - mean));
    }
    Ok(demixed_from_centered(
        &data,
        d,
        n_cond,
        n_bins,
        n_components,
    ))
}

/// Factor analysis of the binned spike counts, one train per neuron, see
/// [`fa_from_centered`].
pub fn factor_analysis(
    trains: &[&[i32]],
    n_factors: usize,
    bin_size: usize,
    n_iter: usize,
) -> (Vec<f64>, Vec<f64>) {
    let d = trains.len();
    if d == 0 {
        return (vec![], vec![]);
    }
    let (mat, _d, t) = binned_centred(trains, bin_size);
    if t == 0 {
        return (vec![0.0; d * n_factors.min(d)], vec![1.0; d]);
    }
    fa_from_centered(&mat, d, t, n_factors, n_iter)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_trains() -> Vec<Vec<i32>> {
        let mut trains = Vec::new();
        for n in 0..5 {
            let mut t = vec![0i32; 200];
            let step = 5 + n * 3;
            for i in (0..200).step_by(step) {
                t[i] = 1;
            }
            trains.push(t);
        }
        trains
    }

    #[test]
    fn test_spike_train_pca_basic() {
        let trains = make_trains();
        let refs: Vec<&[i32]> = trains.iter().map(|t| t.as_slice()).collect();
        let (proj, explained) = spike_train_pca(&refs, 3, 10);
        assert_eq!(explained.len(), 3);
        let total: f64 = explained.iter().sum();
        assert!(total <= 1.0 + 1e-6, "Total explained {total} > 1");
        assert!(explained[0] >= explained[1]);
        assert!(!proj.is_empty());
    }

    #[test]
    fn test_spike_train_pca_empty() {
        let (proj, expl) = spike_train_pca(&[], 3, 10);
        assert!(proj.is_empty());
        assert!(expl.is_empty());
    }

    #[test]
    fn test_spike_train_pca_single_neuron() {
        let train = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let refs = vec![train.as_slice()];
        let (proj, expl) = spike_train_pca(&refs, 1, 2);
        assert_eq!(expl.len(), 1);
        assert!(!proj.is_empty());
    }

    #[test]
    fn test_demixed_pca_basic() {
        let trains_a = make_trains();
        let trains_b: Vec<Vec<i32>> = (0..5)
            .map(|n| {
                let mut t = vec![0i32; 200];
                let step = 3 + n * 2;
                for i in (0..200).step_by(step) {
                    t[i] = 1;
                }
                t
            })
            .collect();
        let cond_a: Vec<&[i32]> = trains_a.iter().map(|t| t.as_slice()).collect();
        let cond_b: Vec<&[i32]> = trains_b.iter().map(|t| t.as_slice()).collect();
        let conditions = vec![cond_a, cond_b];
        let (proj, expl) = demixed_pca(&conditions, 2, 10).unwrap();
        assert_eq!(expl.len(), 2);
        assert_eq!(proj.len(), 2 * 2 * 20);
    }

    #[test]
    fn test_demixed_pca_finds_the_axis_between_opposite_neurons() {
        // Counts (2, 0) and (0, 2): the difference of the neurons carries all variance.
        let conditions: Vec<Vec<&[i32]>> = vec![vec![&[2], &[0]], vec![&[0], &[2]]];
        let (proj, expl) = demixed_pca(&conditions, 2, 1).unwrap();
        assert!((expl[0] - 1.0).abs() < 1e-12 && expl[1].abs() < 1e-12);
        assert!((proj[0].abs() - 2.0_f64.sqrt()).abs() < 1e-12);
        assert!((proj[0] + proj[1]).abs() < 1e-12);
        assert!(proj[2].abs() < 1e-12 && proj[3].abs() < 1e-12);
    }

    #[test]
    fn test_demixed_pca_leaves_the_shared_time_course_out() {
        // x = a s(t) + b c(condition) with a = (3, 1), b = (1, 2): the first component is
        // |b| c(condition) at all times, the share of X_c in the variance is explained.
        let time = [0, 3, 1];
        let counts: Vec<Vec<Vec<i32>>> = (0..2)
            .map(|c| {
                [(3, 1), (1, 2)]
                    .iter()
                    .map(|(a, b)| time.iter().map(|s| a * s + b * c).collect())
                    .collect()
            })
            .collect();
        let conditions: Vec<Vec<&[i32]>> = counts
            .iter()
            .map(|trains| trains.iter().map(Vec::as_slice).collect())
            .collect();
        let (proj, expl) = demixed_pca(&conditions, 1, 1).unwrap();
        for tt in 0..3 {
            assert!((proj[tt] + 0.5 * 5.0_f64.sqrt()).abs() < 1e-12);
            assert!((proj[3 + tt] - 0.5 * 5.0_f64.sqrt()).abs() < 1e-12);
        }
        // |X_c|² = 6 · 5 / 4 and |X_t|² = 2 · 10 · 14 / 3.
        let (condition, shared) = (7.5, 280.0 / 3.0);
        assert!((expl[0] - condition / (condition + shared)).abs() < 1e-12);
    }

    #[test]
    fn test_demixed_pca_without_variance_is_zero() {
        let conditions: Vec<Vec<&[i32]>> = vec![vec![&[1, 1]], vec![&[1, 1]]];
        let (proj, expl) = demixed_pca(&conditions, 1, 1).unwrap();
        assert_eq!(proj, vec![0.0; 4]);
        assert_eq!(expl, vec![0.0]);
    }

    #[test]
    fn test_demixed_pca_needs_the_same_neurons() {
        let conditions: Vec<Vec<&[i32]>> = vec![vec![&[1, 0], &[0, 1]], vec![&[1, 0]]];
        let refused = demixed_pca(&conditions, 1, 1).unwrap_err();
        assert!(
            refused.ends_with("same neurons, got [2, 1] trains"),
            "{refused}"
        );
    }

    #[test]
    fn test_factor_analysis_first_step() {
        // Covariance diag(4, 1): L = diag(2, 1), Psi = (4, 1), so M = 2 I, beta = L^-1 / 2 and
        // E[zz'] = 1 / 2 + 1 / 4 for both factors; the loadings become L / 2 / (3 / 4).
        let mat = [2.0, 2.0, -2.0, -2.0, 1.0, -1.0, 1.0, -1.0];
        let (loadings, psi) = fa_from_centered(&mat, 2, 4, 2, 1);
        for (value, expected) in loadings.iter().zip([4.0 / 3.0, 0.0, 0.0, 2.0 / 3.0]) {
            assert!((value - expected).abs() < 1e-9, "{value} {expected}");
        }
        assert!((psi[0] - 8.0 / 3.0).abs() < 1e-9 && (psi[1] - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn test_demixed_pca_single_condition() {
        let t = [vec![1, 0, 1, 0]];
        let refs: Vec<&[i32]> = t.iter().map(|v| v.as_slice()).collect();
        let (proj, expl) = demixed_pca(&[refs], 2, 2).unwrap();
        assert!(proj.is_empty());
        assert!(expl.is_empty());
    }

    #[test]
    fn test_factor_analysis_basic() {
        let trains = make_trains();
        let refs: Vec<&[i32]> = trains.iter().map(|t| t.as_slice()).collect();
        let (loadings, psi) = factor_analysis(&refs, 2, 10, 20);
        assert_eq!(loadings.len(), 5 * 2);
        assert_eq!(psi.len(), 5);
        assert!(psi.iter().all(|&p| p > 0.0));
    }

    #[test]
    fn test_factor_analysis_empty() {
        let (l, p) = factor_analysis(&[], 2, 10, 20);
        assert!(l.is_empty());
        assert!(p.is_empty());
    }

    #[test]
    fn test_symmetric_eigen_identity() {
        let eye = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let (vals, _) = symmetric_eigen(&eye, 3);
        for v in &vals {
            assert!((v - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_symmetric_eigen_known() {
        // [[2, 1], [1, 2]] -> eigenvalues 3, 1 (descending)
        let a = vec![2.0, 1.0, 1.0, 2.0];
        let (vals, _) = symmetric_eigen(&a, 2);
        assert!((vals[0] - 3.0).abs() < 1e-10);
        assert!((vals[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_symmetric_eigen_sign_canonical() {
        // The dominant entry of each eigenvector column must be positive.
        let a = vec![2.0, 1.0, 1.0, 2.0];
        let (_, vecs) = symmetric_eigen(&a, 2);
        for c in 0..2 {
            let mut pivot = 0usize;
            let mut max_abs = 0.0f64;
            for r in 0..2 {
                if vecs[r * 2 + c].abs() > max_abs {
                    max_abs = vecs[r * 2 + c].abs();
                    pivot = r;
                }
            }
            assert!(vecs[pivot * 2 + c] > 0.0, "column {c} not sign-canonical");
        }
    }

    #[test]
    fn test_spd_solve_matches_inverse() {
        // SPD 2x2; solving A x = b equals A⁻¹ b.
        let a = vec![4.0, 1.0, 1.0, 3.0];
        let b = vec![1.0, 2.0];
        let x = spd_solve(&a, 2, &b, 1);
        let det = 4.0 * 3.0 - 1.0 * 1.0;
        let ref0 = (3.0 * 1.0 - 1.0 * 2.0) / det;
        let ref1 = (-1.0 + 4.0 * 2.0) / det;
        assert!((x[0] - ref0).abs() < 1e-12 && (x[1] - ref1).abs() < 1e-12);
    }

    #[test]
    fn test_pca_explains_variance() {
        let trains = make_trains();
        let refs: Vec<&[i32]> = trains.iter().map(|t| t.as_slice()).collect();
        let (_, explained) = spike_train_pca(&refs, 5, 10);
        let total: f64 = explained.iter().sum();
        assert!(
            (total - 1.0).abs() < 0.05,
            "Total explained {total} should be ~1.0"
        );
    }
}
