// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — GPFA: Gaussian Process Factor Analysis
//
// Yu, Cunningham et al. (2009) J. Neurophysiol. 102:614-635.

use super::basic;
use super::correlation::steps_within;
use nalgebra::{Cholesky, DMatrix, Dyn};

/// EM output: `(trajectories, C, d, R_diag, log_likelihoods)`.
pub type GpfaEmOutput = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

// ── helpers ─────────────────────────────────────────────────────────

/// Squared-exponential GP kernel for `n` time points, `tau` counted in bins.
fn gp_kernel(n: usize, tau: f64, sigma: f64) -> Vec<f64> {
    let mut k = vec![0.0f64; n * n];
    let tau_sq = tau * tau + 1e-12;
    let sigma_sq = sigma * sigma;
    for i in 0..n {
        for j in 0..n {
            let diff = i as f64 - j as f64;
            k[i * n + j] = sigma_sq * (-0.5 * diff * diff / tau_sq).exp();
        }
    }
    k
}

/// Cholesky factor of a symmetric positive-definite row-major matrix (LAPACK-grade
/// dense linear algebra via `nalgebra`). GPFA only factors SPD matrices — the GP
/// prior, the posterior precision and the second-moment matrix — so the
/// decomposition is the numerically stable, ~2x cheaper choice over a general LU.
fn spd_cholesky(a: &[f64], n: usize) -> Cholesky<f64, Dyn> {
    DMatrix::<f64>::from_row_slice(n, n, a)
        .cholesky()
        .expect("GPFA matrix must be symmetric positive-definite")
}

/// log-determinant of an SPD matrix from its Cholesky factor (`2 Σ log L_ii`).
fn chol_logdet(chol: &Cholesky<f64, Dyn>, n: usize) -> f64 {
    let l = chol.l();
    2.0 * (0..n).map(|i| l[(i, i)].ln()).sum::<f64>()
}

/// Inverse of an SPD matrix (row-major in, row-major out) via Cholesky.
fn spd_inverse(a: &[f64], n: usize) -> Vec<f64> {
    let inv = spd_cholesky(a, n).inverse();
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = inv[(i, j)];
        }
    }
    out
}

/// Assemble the posterior precision `M = blkdiag(K_j⁻¹) + AᵀR⁻¹A` (row-major,
/// `n_state × n_state` with `n_state = n_latents · n_bins`) and the GP prior
/// log-determinant `log|K|`.
///
/// `AᵀR⁻¹A` has the Kronecker form `δ_{s,t} (CᵀR⁻¹C)[j,k]`, so it adds the constant
/// `(CᵀR⁻¹C)[j,k]` along the time-diagonal of each `(j, k)` block. Each GP kernel
/// carries a `1e-6` jitter so the regularised kernel is the model kernel everywhere
/// (E-step and likelihood stay mutually consistent), and is Cholesky-factored once
/// to yield both its inverse block and its log-determinant.
fn gpfa_precision(
    c: &[f64],
    r_diag: &[f64],
    k_all: &[Vec<f64>],
    n_neurons: usize,
    n_bins: usize,
    n_latents: usize,
) -> (Vec<f64>, f64) {
    let n_state = n_latents * n_bins;
    let r_inv: Vec<f64> = r_diag.iter().map(|&r| 1.0 / r).collect();
    let mut ctr_inv_c = vec![0.0f64; n_latents * n_latents];
    for i in 0..n_latents {
        for j in 0..n_latents {
            let mut s = 0.0;
            for k in 0..n_neurons {
                s += c[k * n_latents + i] * r_inv[k] * c[k * n_latents + j];
            }
            ctr_inv_c[i * n_latents + j] = s;
        }
    }
    let mut m = vec![0.0f64; n_state * n_state];
    let mut logdet_k = 0.0f64;
    for j in 0..n_latents {
        let mut k_reg = k_all[j].clone();
        for i in 0..n_bins {
            k_reg[i * n_bins + i] += 1e-6;
        }
        let chol = spd_cholesky(&k_reg, n_bins);
        logdet_k += chol_logdet(&chol, n_bins);
        let k_inv = chol.inverse();
        let slj = j * n_bins;
        for i in 0..n_bins {
            for jj in 0..n_bins {
                m[(slj + i) * n_state + (slj + jj)] = k_inv[(i, jj)];
            }
        }
    }
    for j in 0..n_latents {
        for k in 0..n_latents {
            let v = ctr_inv_c[j * n_latents + k];
            for t in 0..n_bins {
                m[(j * n_bins + t) * n_state + (k * n_bins + t)] += v;
            }
        }
    }
    (m, logdet_k)
}

/// E-step: joint Gaussian posterior `p(x|y)` over all latents and time points.
///
/// The posterior precision `M` (see [`gpfa_precision`]) is Cholesky-factored once;
/// the same factor yields the posterior mean (`M⁻¹` applied to `AᵀR⁻¹y`) and the
/// posterior covariance (`M⁻¹`). Working on the `n_state`-dimensional state avoids
/// the dense `(n_neurons·n_bins)²` solve of the naive marginal form.
fn gpfa_e_step(
    y: &[f64],          // n_neurons x n_bins (row-major)
    c: &[f64],          // n_neurons x n_latents
    d: &[f64],          // n_neurons
    r_diag: &[f64],     // n_neurons
    k_all: &[Vec<f64>], // n_latents kernels, each n_bins x n_bins
    n_neurons: usize,
    n_bins: usize,
    n_latents: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n_state = n_latents * n_bins;
    let r_inv: Vec<f64> = r_diag.iter().map(|&r| 1.0 / r).collect();
    let (m, _) = gpfa_precision(c, r_diag, k_all, n_neurons, n_bins, n_latents);

    // rhs[j*nb+t] = sum_k C[k,j] R⁻¹[k] (y[k,t] - d[k])
    let mut rhs = vec![0.0f64; n_state];
    for t in 0..n_bins {
        for j in 0..n_latents {
            let mut s = 0.0;
            for k in 0..n_neurons {
                s += c[k * n_latents + j] * r_inv[k] * (y[k * n_bins + t] - d[k]);
            }
            rhs[j * n_bins + t] = s;
        }
    }

    let chol = spd_cholesky(&m, n_state);
    let x_solved = chol.solve(&DMatrix::from_row_slice(n_state, 1, &rhs));
    let x_vec: Vec<f64> = (0..n_state).map(|i| x_solved[(i, 0)]).collect();
    let sigma = chol.inverse();

    // xx_post = Σ_t [ x_t x_tᵀ + Σ_post(t) ], Σ_post(t) the n_latents×n_latents
    // block of M⁻¹ at the latent indices sharing time t.
    let mut xx_post = vec![0.0f64; n_latents * n_latents];
    for t in 0..n_bins {
        for j in 0..n_latents {
            let xj = x_vec[j * n_bins + t];
            for k in 0..n_latents {
                let xk = x_vec[k * n_bins + t];
                xx_post[j * n_latents + k] += xj * xk + sigma[(j * n_bins + t, k * n_bins + t)];
            }
        }
    }

    (x_vec, xx_post)
}

/// M-step: update C, d, R.
///
/// C and d solve one regression of the counts on the latents and a constant. With sums of products
/// around the means, its normal equations give `C = S_yx S_xx^-1` and `d = mean(y) - C mean(x)`.
fn gpfa_m_step(
    y: &[f64],
    x_post: &[f64],
    xx_post: &[f64],
    n_neurons: usize,
    n_bins: usize,
    n_latents: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let row_means = |rows: &[f64], n: usize| -> Vec<f64> {
        let mean =
            |i: usize| rows[i * n_bins..(i + 1) * n_bins].iter().sum::<f64>() / n_bins as f64;
        (0..n).map(mean).collect()
    };
    let (y_mean, x_mean) = (row_means(y, n_neurons), row_means(x_post, n_latents));

    // Y_centered
    // Yx = Y_centered @ x_post^T (n_neurons x n_latents)
    let mut yx = vec![0.0f64; n_neurons * n_latents];
    for i in 0..n_neurons {
        for j in 0..n_latents {
            let mut s = 0.0;
            for t in 0..n_bins {
                s += (y[i * n_bins + t] - y_mean[i]) * x_post[j * n_bins + t];
            }
            yx[i * n_latents + j] = s;
        }
    }

    // C_new = Yx @ inv(S_xx + eps*I). S_xx holds the posterior covariance, so it is SPD.
    let mut xx_reg = xx_post.to_vec();
    for i in 0..n_latents {
        for j in 0..n_latents {
            xx_reg[i * n_latents + j] -= n_bins as f64 * x_mean[i] * x_mean[j];
        }
        xx_reg[i * n_latents + i] += 1e-8;
    }
    let xx_inv = spd_inverse(&xx_reg, n_latents);
    let mut c_new = vec![0.0f64; n_neurons * n_latents];
    for i in 0..n_neurons {
        for j in 0..n_latents {
            let mut s = 0.0;
            for k in 0..n_latents {
                s += yx[i * n_latents + k] * xx_inv[k * n_latents + j];
            }
            c_new[i * n_latents + j] = s;
        }
    }

    let shift = |i: usize| -> f64 {
        (0..n_latents)
            .map(|j| c_new[i * n_latents + j] * x_mean[j])
            .sum()
    };
    let d_new = (0..n_neurons).map(|i| y_mean[i] - shift(i)).collect();

    // R_new = diag(S_yy - C S_xy) / T
    let mut r_new = vec![0.0f64; n_neurons];
    for i in 0..n_neurons {
        let yyt: f64 = (0..n_bins)
            .map(|t| {
                let v = y[i * n_bins + t] - y_mean[i];
                v * v
            })
            .sum::<f64>()
            / n_bins as f64;
        // C[i,:] @ x_post @ Y_centered[i,:]^T / T
        let mut cxy = 0.0;
        for j in 0..n_latents {
            for t in 0..n_bins {
                cxy += c_new[i * n_latents + j]
                    * x_post[j * n_bins + t]
                    * (y[i * n_bins + t] - y_mean[i]);
            }
        }
        cxy /= n_bins as f64;
        r_new[i] = (yyt - cxy).max(1e-6);
    }

    (c_new, d_new, r_new)
}

/// Exact marginal Gaussian log-likelihood via the Woodbury identity.
///
/// The marginal covariance `Σ = A K Aᵀ + (I_T ⊗ R)` is never formed densely.
/// The Woodbury identity and the matrix-determinant lemma route both the quadratic
/// form and the log-determinant through the `n_state × n_state` posterior precision
/// `M = K⁻¹ + AᵀR⁻¹A` (Cholesky-factored):
///
/// ```text
/// yᵀ Σ⁻¹ y = yᵀ R⁻¹ y − (AᵀR⁻¹y)ᵀ M⁻¹ (AᵀR⁻¹y)
/// log|Σ|   = log|M| + log|K| + log|R_big|
/// ```
///
/// This is the structured estimator of Yu et al. (2009): the exact marginal
/// likelihood of the regularised model (the GP kernels carry the same `1e-6` jitter
/// as the E-step), not an approximation.
fn gpfa_log_likelihood(
    y: &[f64],
    c: &[f64],
    d: &[f64],
    r_diag: &[f64],
    k_all: &[Vec<f64>],
    n_neurons: usize,
    n_bins: usize,
    n_latents: usize,
) -> f64 {
    let n_obs = n_neurons * n_bins;
    let n_state = n_latents * n_bins;
    let r_inv: Vec<f64> = r_diag.iter().map(|&r| 1.0 / r).collect();
    let (m, logdet_k) = gpfa_precision(c, r_diag, k_all, n_neurons, n_bins, n_latents);

    let mut rhs = vec![0.0f64; n_state];
    for t in 0..n_bins {
        for j in 0..n_latents {
            let mut s = 0.0;
            for k in 0..n_neurons {
                s += c[k * n_latents + j] * r_inv[k] * (y[k * n_bins + t] - d[k]);
            }
            rhs[j * n_bins + t] = s;
        }
    }

    let chol = spd_cholesky(&m, n_state);
    let logdet_m = chol_logdet(&chol, n_state);
    let x_mean = chol.solve(&DMatrix::from_row_slice(n_state, 1, &rhs));
    let rhs_x_mean: f64 = (0..n_state).map(|i| rhs[i] * x_mean[(i, 0)]).sum();

    let mut y_rinv_y = 0.0f64;
    for k in 0..n_neurons {
        for t in 0..n_bins {
            let v = y[k * n_bins + t] - d[k];
            y_rinv_y += r_inv[k] * v * v;
        }
    }
    let quad = y_rinv_y - rhs_x_mean;
    let logdet_r_big = n_bins as f64 * r_diag.iter().map(|&r| r.ln()).sum::<f64>();
    let logdet_sigma = logdet_m + logdet_k + logdet_r_big;
    -0.5 * (quad + logdet_sigma + n_obs as f64 * (2.0 * std::f64::consts::PI).ln())
}

/// Run the GPFA EM loop from a fixed initialisation (the dispatchable kernel).
///
/// Returns `(trajectories, C, d, R_diag, log_likelihoods)`. The GP timescales
/// `tau` count bins and are held fixed, so the kernels are constant across iterations.
#[allow(clippy::too_many_arguments)]
pub fn gpfa_em_from_init(
    y: &[f64],
    c0: &[f64],
    d0: &[f64],
    r0_diag: &[f64],
    tau: &[f64],
    n_neurons: usize,
    n_bins: usize,
    n_latents: usize,
    max_iter: usize,
    tol: f64,
) -> GpfaEmOutput {
    let k_all: Vec<Vec<f64>> = (0..n_latents)
        .map(|j| gp_kernel(n_bins, tau[j], 1.0))
        .collect();
    let mut c = c0.to_vec();
    let mut d = d0.to_vec();
    let mut r = r0_diag.to_vec();
    let mut log_liks: Vec<f64> = Vec::new();
    let mut x_post = vec![0.0f64; n_latents * n_bins];

    for _ in 0..max_iter {
        let (xp, xx_post) = gpfa_e_step(y, &c, &d, &r, &k_all, n_neurons, n_bins, n_latents);
        x_post = xp;
        let (c_new, d_new, r_new) = gpfa_m_step(y, &x_post, &xx_post, n_neurons, n_bins, n_latents);
        c = c_new;
        d = d_new;
        r = r_new;
        let ll = gpfa_log_likelihood(y, &c, &d, &r, &k_all, n_neurons, n_bins, n_latents);
        log_liks.push(ll);
        if log_liks.len() > 1 {
            let prev = log_liks[log_liks.len() - 2];
            if (ll - prev).abs() < tol {
                break;
            }
        }
    }

    (x_post, c, d, r, log_liks)
}

// ── public API ──────────────────────────────────────────────────────

/// GPFA result.
pub struct GpfaResult {
    /// Latent trajectories, row-major `(n_latents, n_bins)`.
    pub trajectories: Vec<f64>,
    /// Loading matrix, row-major `(n_neurons, n_latents)`.
    pub c: Vec<f64>,
    /// Mean vector `(n_neurons)`.
    pub d: Vec<f64>,
    /// Noise diagonal `(n_neurons)`.
    pub r: Vec<f64>,
    /// GP timescales in ms `(n_latents)`.
    pub tau: Vec<f64>,
    /// Log-likelihoods per iteration.
    pub log_likelihoods: Vec<f64>,
    /// Number of latent dimensions.
    pub n_latents: usize,
    /// Number of time bins.
    pub n_bins: usize,
    /// Number of neurons.
    pub n_neurons: usize,
}

/// Counts of parallel trains, row-major with one row per neuron, the number of bins and the true
/// width of a bin (ms). The whole steps in `bin_ms` make a bin, at least one; the shortest train sets
/// the number of bins.
fn binned_counts(
    trains: &[&[i32]],
    bin_ms: f64,
    dt: f64,
) -> Result<(Vec<f64>, usize, f64), String> {
    let bin_steps = steps_within(bin_ms, dt * 1000.0)?.max(1);
    let n_bins = trains
        .iter()
        .map(|t| t.len() / bin_steps)
        .min()
        .unwrap_or(0);
    let counts = trains.iter().flat_map(|train| {
        let binned = basic::bin_spike_train(train, bin_steps);
        binned.into_iter().take(n_bins).map(|count| count as f64)
    });
    Ok((counts.collect(), n_bins, bin_steps as f64 * dt * 1000.0))
}

/// Start values `(C, d, R_diag)` from a principal component analysis, as `gpfa_pca_init` in Python.
///
/// `C` holds the first left singular vectors of the centred counts, scaled by their singular values
/// divided by `sqrt(n_bins)`. The first entry of largest magnitude in each column is positive.
fn pca_init(y: &[f64], n_neurons: usize, n_bins: usize, n_latents: usize) -> [Vec<f64>; 3] {
    let row = |i: usize| &y[i * n_bins..(i + 1) * n_bins];
    let d: Vec<f64> = (0..n_neurons)
        .map(|i| row(i).iter().sum::<f64>() / n_bins as f64)
        .collect();
    let centred = DMatrix::from_fn(n_neurons, n_bins, |i, t| row(i)[t] - d[i]);
    let variance = |i: usize| centred.row(i).norm_squared() / n_bins as f64;
    let r = (0..n_neurons).map(|i| variance(i) + 1e-4).collect();

    let svd = centred.clone().svd(true, false);
    let mut c = vec![0.0; n_neurons * n_latents];
    if let Some(u) = svd.u {
        for j in 0..n_latents {
            let column = u.column(j);
            let largest = column.iter().fold(
                0.0_f64,
                |best, x| if x.abs() > best.abs() { *x } else { best },
            );
            let scale = svd.singular_values[j] / (n_bins as f64).sqrt();
            let scale = if largest < 0.0 { -scale } else { scale };
            (0..n_neurons).for_each(|i| c[i * n_latents + j] = column[i] * scale);
        }
    }
    [c, d, r]
}

/// Extract smooth latent trajectories from parallel spike trains (Yu et al. 2009).
///
/// The start values come from a principal component analysis, so nothing is random. The timescales
/// stay at two bins. No trains and trains shorter than a bin give an empty result. A step that is not
/// above zero and a negative width are refused.
pub fn gpfa(
    trains: &[&[i32]],
    n_latents: usize,
    bin_ms: f64,
    dt: f64,
    max_iter: usize,
    tol: f64,
) -> Result<GpfaResult, String> {
    let n_neurons = trains.len();
    let (y, n_bins, width_ms) = binned_counts(trains, bin_ms, dt)?;
    let nl = n_latents.min(n_neurons).min(n_bins);
    let [c0, d0, r0] = if n_bins > 0 {
        pca_init(&y, n_neurons, n_bins, nl)
    } else {
        [vec![], vec![], vec![]]
    };
    let (trajectories, c, d, r, log_likelihoods) = if n_bins > 0 {
        gpfa_em_from_init(
            &y,
            &c0,
            &d0,
            &r0,
            &vec![2.0; nl],
            n_neurons,
            n_bins,
            nl,
            max_iter,
            tol,
        )
    } else {
        (vec![], c0, d0, r0, vec![])
    };
    Ok(GpfaResult {
        trajectories,
        c,
        d,
        r,
        tau: vec![2.0 * width_ms; nl],
        log_likelihoods,
        n_latents: nl,
        n_bins,
        n_neurons,
    })
}

/// Infer the latent trajectories of new spike trains from fitted parameters.
///
/// `tau` holds times in ms. No trains and no parameters give an empty result.
#[allow(clippy::too_many_arguments)]
pub fn gpfa_transform(
    new_trains: &[&[i32]],
    c: &[f64],
    d: &[f64],
    r_diag: &[f64],
    tau: &[f64],
    n_latents: usize,
    bin_ms: f64,
    dt: f64,
) -> Result<Vec<f64>, String> {
    let n_neurons = new_trains.len();
    if n_neurons == 0 || c.is_empty() {
        return Ok(vec![]);
    }
    if [c.len(), d.len(), r_diag.len(), tau.len()]
        != [n_neurons * n_latents, n_neurons, n_neurons, n_latents]
    {
        return Err(format!(
            "the parameters do not fit {n_neurons} trains and {n_latents} latents"
        ));
    }
    let (y, n_bins, width_ms) = binned_counts(new_trains, bin_ms, dt)?;
    if n_bins == 0 {
        return Ok(vec![]);
    }
    let kernel = |t: &f64| gp_kernel(n_bins, t / width_ms, 1.0);
    let k_all: Vec<Vec<f64>> = tau.iter().map(kernel).collect();
    let (x_post, _) = gpfa_e_step(&y, c, d, r_diag, &k_all, n_neurons, n_bins, n_latents);
    Ok(x_post)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_trains() -> Vec<Vec<i32>> {
        let mut trains = Vec::new();
        for n in 0..4 {
            let mut t = vec![0i32; 100];
            let step = 3 + n * 2;
            for i in (0..100).step_by(step) {
                t[i] = 1;
            }
            trains.push(t);
        }
        trains
    }

    #[test]
    fn test_gpfa_basic() {
        let trains = make_trains();
        let refs: Vec<&[i32]> = trains.iter().map(|t| t.as_slice()).collect();
        let result = gpfa(&refs, 2, 10.0, 0.001, 5, 1e-4).unwrap();
        assert_eq!(result.n_neurons, 4);
        assert_eq!(result.n_latents, 2);
        assert!(!result.trajectories.is_empty());
        assert!(!result.log_likelihoods.is_empty());
    }

    #[test]
    fn test_gpfa_empty() {
        let result = gpfa(&[], 2, 10.0, 0.001, 5, 1e-4).unwrap();
        assert_eq!(result.n_neurons, 0);
        assert!(result.trajectories.is_empty());
    }

    #[test]
    fn test_gpfa_single_neuron() {
        let train = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let refs = vec![train.as_slice()];
        let result = gpfa(&refs, 1, 5.0, 0.001, 3, 1e-4).unwrap();
        assert_eq!(result.n_neurons, 1);
        assert_eq!(result.n_latents, 1);
    }

    /// Every M step raises the likelihood, or leaves it within the jitter of the solve.
    #[test]
    fn no_iteration_lowers_the_likelihood() {
        let trains = make_trains();
        let refs: Vec<&[i32]> = trains.iter().map(|t| t.as_slice()).collect();
        let result = gpfa(&refs, 2, 10.0, 0.001, 20, 0.0).unwrap();
        for pair in result.log_likelihoods.windows(2) {
            assert!(pair[1] > pair[0] - 1e-6, "{pair:?}");
        }
    }

    /// Counts 1 and 3 with the certain latents 0 and 1 lie on the line `1 + 2 x`.
    #[test]
    fn loadings_and_offsets_are_solved_together() {
        let (c, d, r) = gpfa_m_step(&[1.0, 3.0], &[0.0, 1.0], &[1.0], 1, 2, 1);
        assert!((c[0] - 2.0).abs() < 1e-6 && (d[0] - 1.0).abs() < 1e-6);
        assert_eq!(r, [1e-6]);
    }

    /// The counts are `[2, 2, 0, 0]` and `[1, 1, 3, 3]`: the centred rows are `(1, 1, -1, -1)` times 1
    /// and -1, with the singular value `sqrt(8)`.
    #[test]
    fn the_first_loadings_are_principal_components() {
        let y = [2.0, 2.0, 0.0, 0.0, 1.0, 1.0, 3.0, 3.0];
        let [c, d, r] = pca_init(&y, 2, 4, 1);
        assert_eq!(d, [1.0, 2.0]);
        assert!(r.iter().all(|x| (x - 1.0001).abs() < 1e-12));
        assert!((c[0].abs() - 1.0).abs() < 1e-12 && (c[0] + c[1]).abs() < 1e-12);
    }

    /// 2.5 ms at steps of 1 ms make bins of 2 ms, so two bins are 4 ms.
    #[test]
    fn timescales_are_two_bins_in_milliseconds() {
        let trains = make_trains();
        let refs: Vec<&[i32]> = trains.iter().map(|t| t.as_slice()).collect();
        let result = gpfa(&refs, 2, 2.5, 0.001, 1, 1e-4).unwrap();
        assert_eq!((result.n_bins, result.tau), (50, vec![4.0; 2]));
    }

    /// One neuron with `y = x + noise` of variance 1 in two bins: the posterior mean is
    /// `K (K + I)^-1 y` with the correlation `k = exp(-(10 / 40)^2 / 2)` of the bins, which is
    /// `(2 - k^2, k) / (4 - k^2)` for `y = (1, 0)`.
    #[test]
    fn the_projection_reads_the_timescale_as_a_time() {
        let mut train = [0; 20];
        train[4] = 1;
        let x = gpfa_transform(&[&train], &[1.0], &[0.0], &[1.0], &[40.0], 1, 10.0, 0.001).unwrap();
        let k = (-0.5 * 0.25_f64.powi(2)).exp();
        for (got, wanted) in x.iter().zip([2.0 - k * k, k]) {
            assert!((got - wanted / (4.0 - k * k)).abs() < 1e-5, "{x:?}");
        }
    }

    #[test]
    fn unusable_arguments_are_refused() {
        let train: &[i32] = &[1, 0, 1, 0];
        assert!(gpfa(&[train], 1, 10.0, 0.0, 5, 1e-4).is_err());
        assert!(gpfa_transform(&[train], &[1.0], &[0.0], &[1.0], &[4.0], 1, -1.0, 0.001).is_err());
        assert!(gpfa_transform(&[train], &[1.0], &[], &[1.0], &[4.0], 1, 1.0, 0.001).is_err());
        let short = gpfa(&[train], 1, 10.0, 0.001, 5, 1e-4).unwrap();
        assert_eq!(
            (short.n_neurons, short.n_bins, short.trajectories.len()),
            (1, 0, 0)
        );
        let none = gpfa_transform(&[train], &[1.0], &[0.0], &[1.0], &[4.0], 1, 10.0, 0.001);
        assert_eq!(none, Ok(vec![]));
    }

    #[test]
    fn test_gpfa_transform() {
        let trains = make_trains();
        let refs: Vec<&[i32]> = trains.iter().map(|t| t.as_slice()).collect();
        let result = gpfa(&refs, 2, 10.0, 0.001, 5, 1e-4).unwrap();

        let new_trains = make_trains();
        let new_refs: Vec<&[i32]> = new_trains.iter().map(|t| t.as_slice()).collect();
        let projected = gpfa_transform(
            &new_refs,
            &result.c,
            &result.d,
            &result.r,
            &result.tau,
            result.n_latents,
            10.0,
            0.001,
        )
        .unwrap();
        assert!(!projected.is_empty());
        assert_eq!(projected.len(), result.n_latents * result.n_bins);
    }

    #[test]
    fn test_gpfa_transform_empty() {
        let proj = gpfa_transform(&[], &[], &[], &[], &[], 0, 10.0, 0.001).unwrap();
        assert!(proj.is_empty());
    }

    #[test]
    fn test_gp_kernel_shape() {
        let k = gp_kernel(10, 5.0, 1.0);
        assert_eq!(k.len(), 100);
        // Diagonal should be sigma^2
        for i in 0..10 {
            assert!((k[i * 10 + i] - 1.0).abs() < 1e-10);
        }
        // Should be symmetric
        for i in 0..10 {
            for j in 0..10 {
                assert!((k[i * 10 + j] - k[j * 10 + i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_gp_kernel_decay() {
        let k = gp_kernel(20, 3.0, 1.0);
        // Off-diagonal should decay with distance
        assert!(k[1] > k[10]);
    }
}
