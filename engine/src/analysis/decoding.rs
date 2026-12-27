use rayon::prelude::*;
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Neural population decoding algorithms

use nalgebra::{Cholesky, DMatrix};
use std::f64::consts::PI;

/// Complete windows of the shortest train, after the check that every train has its
/// direction and its baseline and that a window holds a step.
pub fn complete_windows(
    trains: &[&[i32]],
    preferred_directions: &[f64],
    window: usize,
    baseline: Option<&[f64]>,
) -> Result<usize, String> {
    if window == 0 {
        return Err("window must be at least one time step, got 0".to_string());
    }
    let n_trains = trains.len();
    let n_baselines = baseline.map_or(n_trains, <[f64]>::len);
    if preferred_directions.len() != n_trains || n_baselines != n_trains {
        return Err(format!(
            "{n_trains} trains need as many preferred directions and baselines, got {} and {}",
            preferred_directions.len(),
            n_baselines
        ));
    }
    Ok(trains.iter().map(|t| t.len()).min().unwrap_or(0) / window)
}

/// Direction of the population vector in every window.
///
/// Each neuron votes for its preferred direction `theta_i` with the weight `n_i - b_i`, its
/// spike count in the window less its baseline count. The decoded direction is the angle of
/// `sum_i (n_i - b_i) (cos theta_i, sin theta_i)` (Dayan and Abbott 2001, Theoretical
/// Neuroscience, equation 3.24, for equal peak rates). Without `baseline` the raw counts are
/// the weights: right when equal baselines cancel over evenly spread directions.
/// trains: spike counts per time step, one train per neuron; the shortest sets the length.
/// preferred_directions: radians. baseline: expected count in one window. One of each per train.
/// Returns one angle per complete window, zero where the vector vanishes.
pub fn population_vector_decode(
    trains: &[&[i32]],
    preferred_directions: &[f64],
    window: usize,
    baseline: Option<&[f64]>,
) -> Result<Vec<f64>, String> {
    let n_bins = complete_windows(trains, preferred_directions, window, baseline)?;
    if n_bins == 0 {
        return Ok(Vec::new()); // Rayon would start its workers even for an empty range.
    }
    let axes: Vec<(f64, f64)> = preferred_directions.iter().map(|d| d.sin_cos()).collect();
    Ok((0..n_bins)
        .into_par_iter()
        .map(|b| {
            let (mut x, mut y) = (0.0_f64, 0.0_f64);
            for (i, (train, (sin, cos))) in trains.iter().zip(&axes).enumerate() {
                let steps = &train[b * window..(b + 1) * window];
                let count: i64 = steps.iter().map(|&v| i64::from(v)).sum();
                let weight = count as f64 - baseline.map_or(0.0, |counts| counts[i]);
                x += weight * cos;
                y += weight * sin;
            }
            y.atan2(x)
        })
        .collect())
}

/// Stimulus with the largest posterior probability of independent Poisson counts.
///
/// Maximises `ln p(s) + sum_j (n_j ln m_sj - m_sj)` (Dayan and Abbott 2001, Theoretical
/// Neuroscience, equations 3.30 and 3.35). The means `m_sj` are expected counts in the
/// counting window: rates in hertz times the length of the window in seconds. Means below
/// 1e-10 count as 1e-10.
/// spike_counts: (n_neurons,). tuning_rates: expected counts (n_stimuli × n_neurons,
/// row-major flat). prior: (n_stimuli,) or empty for uniform.
/// Returns the stimulus index, the lowest one of a tie, and zero without stimuli.
pub fn bayesian_decode(
    spike_counts: &[f64],
    tuning_rates: &[f64],
    n_stimuli: usize,
    n_neurons: usize,
    prior: &[f64],
) -> usize {
    (0..n_stimuli)
        .into_par_iter()
        .map(|s| {
            let probability = if prior.is_empty() {
                1.0 / n_stimuli as f64
            } else {
                prior[s]
            };
            let means = &tuning_rates[s * n_neurons..(s + 1) * n_neurons];
            let log_likelihood: f64 = spike_counts
                .iter()
                .zip(means)
                .map(|(count, mean)| {
                    let mean = mean.max(1e-10);
                    count * mean.ln() - mean
                })
                .sum();
            (s, (probability + 1e-30).ln() + log_likelihood)
        })
        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
        .map_or(0, |(s, _)| s)
}

/// Stimulus under which the Poisson counts are most likely: `bayesian_decode` with equal
/// prior probabilities. `tuning_rates` holds expected counts in the counting window.
pub fn maximum_likelihood_decode(
    spike_counts: &[f64],
    tuning_rates: &[f64],
    n_stimuli: usize,
    n_neurons: usize,
) -> usize {
    bayesian_decode(spike_counts, tuning_rates, n_stimuli, n_neurons, &[])
}

/// Linear discriminant analysis: normal classes with one covariance `S` in common.
///
/// Returns the class with the largest `x' S^-1 mu_c - mu_c' S^-1 mu_c / 2 + ln(n_c / n)`,
/// computed as `ln(n_c / n) - (x - mu_c)' S^-1 (x - mu_c) / 2`, which differs from it by a
/// term that all classes share. `S` is the scatter around the class means divided by `n`,
/// with 1e-8 added to its diagonal. Two classes are separated along the direction of
/// Fisher (1936), doi:10.1111/j.1469-1809.1936.tb02137.x.
///
/// train_data: (n_samples × n_features, row-major flat). labels: (n_samples,).
/// test_point: (n_features,). Returns the label; the smallest label wins a tie, a single
/// class is returned as it is, and zero without training points. An error says that `S` is
/// not positive definite.
pub fn linear_discriminant_decode(
    train_data: &[f64],
    n_samples: usize,
    n_features: usize,
    labels: &[i64],
    test_point: &[f64],
) -> Result<i64, &'static str> {
    // Unique classes
    let mut classes: Vec<i64> = labels[..n_samples].to_vec();
    classes.sort();
    classes.dedup();
    if classes.len() < 2 {
        return Ok(classes.first().copied().unwrap_or(0));
    }

    // Class means (parallelised)
    let (class_means, class_indices): (Vec<Vec<f64>>, Vec<Vec<usize>>) = classes
        .par_iter()
        .map(|&c| {
            let indices: Vec<usize> = (0..n_samples).filter(|&i| labels[i] == c).collect();
            let mut mean = vec![0.0_f64; n_features];
            for &idx in &indices {
                let row = &train_data[idx * n_features..(idx + 1) * n_features];
                for f in 0..n_features {
                    mean[f] += row[f];
                }
            }
            let n_c = indices.len() as f64;
            for v in &mut mean {
                *v /= n_c;
            }
            (mean, indices)
        })
        .unzip();

    // Scatter around the class means, then divided by the number of samples
    let nf = n_features;
    let mut covariance = vec![0.0_f64; nf * nf];
    for (ci, indices) in class_indices.iter().enumerate() {
        let mean = &class_means[ci];
        for &idx in indices {
            for i in 0..nf {
                let di = train_data[idx * nf + i] - mean[i];
                for j in 0..nf {
                    let dj = train_data[idx * nf + j] - mean[j];
                    covariance[i * nf + j] += di * dj;
                }
            }
        }
    }
    for value in &mut covariance {
        *value /= n_samples as f64;
    }
    for i in 0..nf {
        covariance[i * nf + i] += 1e-8;
    }

    // Column ci holds mu_ci - x; one factorisation solves the columns of all classes.
    let n_classes = classes.len();
    let mut offsets = vec![0.0_f64; nf * n_classes];
    for (ci, mean) in class_means.iter().enumerate() {
        for f in 0..nf {
            offsets[f * n_classes + ci] = mean[f] - test_point[f];
        }
    }
    let solved = solve_spd(&covariance, &offsets, nf, n_classes)
        .ok_or("the common covariance of the classes is not positive definite")?;

    let mut best_class = classes[0];
    let mut best_score = f64::NEG_INFINITY;
    for (ci, &c) in classes.iter().enumerate() {
        let distance: f64 = (0..nf)
            .map(|f| offsets[f * n_classes + ci] * solved[f * n_classes + ci])
            .sum();
        let score = (class_indices[ci].len() as f64 / n_samples as f64).ln() - 0.5 * distance;
        if score > best_score {
            best_score = score;
            best_class = c;
        }
    }
    Ok(best_class)
}

/// Gaussian naive Bayes: independent normal features with a mean and variance per class.
///
/// Returns the class with the largest `ln(n_c / n) + sum_f ln N(x_f; mu_cf, v_cf)`, where
/// `v_cf` is the mean squared deviation from the class mean plus 1e-10 (Mitchell 1997,
/// Machine Learning, chapter 6, with normal distributions).
///
/// train_data: (n_samples × n_features, row-major flat). labels: (n_samples,).
/// test_point: (n_features,). Returns the label; the smallest label wins a tie, and zero
/// without training points.
pub fn naive_bayes_decode(
    train_data: &[f64],
    n_samples: usize,
    n_features: usize,
    labels: &[i64],
    test_point: &[f64],
) -> i64 {
    let mut classes: Vec<i64> = labels[..n_samples].to_vec();
    classes.sort();
    classes.dedup();

    let mut best_class = classes.first().copied().unwrap_or(0);
    let mut best_log_p = f64::NEG_INFINITY;

    for &c in &classes {
        let indices: Vec<usize> = (0..n_samples).filter(|&i| labels[i] == c).collect();
        let n_c = indices.len() as f64;
        let log_prior = (n_c / n_samples as f64).ln();

        // Per-feature mean and variance
        let mut log_likelihood = 0.0_f64;
        for f in 0..n_features {
            let vals: Vec<f64> = indices
                .iter()
                .map(|&i| train_data[i * n_features + f])
                .collect();
            let mu: f64 = vals.iter().sum::<f64>() / n_c;
            let var: f64 = vals.iter().map(|&v| (v - mu).powi(2)).sum::<f64>() / n_c + 1e-10;
            let x = test_point[f];
            log_likelihood += -0.5 * ((2.0 * PI * var).ln() + (x - mu).powi(2) / var);
        }

        let log_p = log_prior + log_likelihood;
        if log_p > best_log_p {
            best_log_p = log_p;
            best_class = c;
        }
    }
    best_class
}

/// Solve the symmetric positive-definite system `A X = B` via Cholesky factorisation.
/// `a` is n×n and `b` n×m, both row-major; returns X (n×m, row-major), or `None` if `a` is
/// not positive definite.
fn solve_spd(a: &[f64], b: &[f64], n: usize, m: usize) -> Option<Vec<f64>> {
    let a_mat = DMatrix::<f64>::from_row_slice(n, n, a);
    let b_mat = DMatrix::<f64>::from_row_slice(n, m, b);
    let x = Cholesky::new(a_mat)?.solve(&b_mat);
    Some(x.transpose().as_slice().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── population_vector_decode ────────────────────────────────────

    #[test]
    fn test_pv_single_neuron_right() {
        let train = vec![1i32; 100];
        let decoded = population_vector_decode(&[&train], &[0.0], 50, None).unwrap();
        assert_eq!(decoded, vec![0.0, 0.0]);
    }

    #[test]
    fn test_pv_two_neurons_45deg() {
        // Two neurons: one at 0, one at π/2, equal firing → 45°
        let train = vec![1i32; 100];
        let decoded =
            population_vector_decode(&[&train, &train], &[0.0, PI / 2.0], 100, None).unwrap();
        assert_eq!(decoded.len(), 1);
        assert!((decoded[0] - PI / 4.0).abs() < 1e-10, "got {}", decoded[0]);
    }

    #[test]
    fn test_pv_baselines_do_not_vote() {
        // Counts 15 and 10 over baselines of 10 at 0 and 90 degrees point to 0 degrees;
        // without the baselines they point to atan2(10, 15).
        let first: Vec<i32> = (0..20).map(|step| i32::from(step < 15)).collect();
        let second: Vec<i32> = (0..20).map(|step| i32::from(step < 10)).collect();
        let decode = |baseline: Option<&[f64]>| {
            population_vector_decode(&[&first, &second], &[0.0, PI / 2.0], 20, baseline).unwrap()[0]
        };
        assert!(decode(Some(&[10.0, 10.0])).abs() < 1e-12);
        assert!((decode(None) - 10.0_f64.atan2(15.0)).abs() < 1e-12);
    }

    #[test]
    fn test_pv_silent_window_is_zero() {
        let decoded = population_vector_decode(&[&[0i32; 10]], &[PI], 5, None).unwrap();
        assert_eq!(decoded, vec![0.0, 0.0]);
    }

    #[test]
    fn test_pv_nothing_to_decode() {
        assert!(population_vector_decode(&[], &[], 50, None)
            .unwrap()
            .is_empty());
        let train = vec![1i32; 10];
        assert!(population_vector_decode(&[&train], &[0.0], 100, None)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_pv_refuses_missing_directions_and_empty_windows() {
        let train = vec![1i32; 10];
        let trains: [&[i32]; 2] = [&train, &train];
        let missing = population_vector_decode(&trains, &[0.0], 5, None).unwrap_err();
        assert!(missing.contains("2 trains need as many"), "{missing}");
        let surplus = population_vector_decode(&trains, &[0.0, 1.0], 5, Some(&[1.0; 3]));
        assert!(surplus.unwrap_err().ends_with("got 2 and 3"));
        assert!(population_vector_decode(&trains, &[0.0, 1.0], 0, None).is_err());
    }

    // ── bayesian_decode ─────────────────────────────────────────────

    #[test]
    fn test_bayesian_obvious() {
        // 2 stimuli, 2 neurons. Stimulus 0: high rate neuron 0, low neuron 1.
        let tuning = vec![10.0, 0.1, 0.1, 10.0]; // 2×2
        let counts = vec![8.0, 0.0]; // neuron 0 fires a lot → stimulus 0
        let s = bayesian_decode(&counts, &tuning, 2, 2, &[]);
        assert_eq!(s, 0, "high neuron 0 firing → stimulus 0");
    }

    #[test]
    fn test_bayesian_with_prior() {
        let tuning = vec![5.0, 5.0, 5.0, 5.0]; // equal tuning
        let counts = vec![5.0, 5.0];
        let prior = vec![0.1, 0.9]; // strong prior for stimulus 1
        let s = bayesian_decode(&counts, &tuning, 2, 2, &prior);
        assert_eq!(s, 1, "equal evidence + strong prior → stimulus 1");
    }

    #[test]
    fn test_bayesian_tie_goes_to_the_lowest_index() {
        // Four stimuli with one tuning; the last three share the largest prior.
        let tuning = vec![5.0; 8];
        let decode = |prior: &[f64]| bayesian_decode(&[5.0, 5.0], &tuning, 4, 2, prior);
        assert_eq!(decode(&[]), 0);
        assert_eq!(decode(&[0.1, 0.3, 0.3, 0.3]), 1);
    }

    #[test]
    fn test_bayesian_without_neurons_or_stimuli() {
        assert_eq!(bayesian_decode(&[], &[], 2, 0, &[0.2, 0.8]), 1);
        assert_eq!(bayesian_decode(&[], &[], 0, 0, &[]), 0);
    }

    // ── maximum_likelihood_decode ───────────────────────────────────

    #[test]
    fn test_ml_matches_bayesian_uniform() {
        let tuning = vec![10.0, 0.1, 0.1, 10.0];
        let counts = vec![0.0, 8.0]; // neuron 1 fires → stimulus 1
        let s_ml = maximum_likelihood_decode(&counts, &tuning, 2, 2);
        let s_bay = bayesian_decode(&counts, &tuning, 2, 2, &[]);
        assert_eq!(s_ml, s_bay);
        assert_eq!(s_ml, 1);
    }

    // ── linear_discriminant_decode ──────────────────────────────────

    #[test]
    fn test_lda_separable() {
        // Class 0: features around (0, 0). Class 1: around (10, 10).
        #[rustfmt::skip]
        let data = vec![
            0.0, 0.0,
            0.1, 0.1,
            -0.1, 0.1,
            10.0, 10.0,
            10.1, 9.9,
            9.9, 10.1,
        ];
        let labels = vec![0_i64, 0, 0, 1, 1, 1];
        // Test at class centroids: class 1 centroid should decode to 1
        assert_eq!(
            linear_discriminant_decode(&data, 6, 2, &labels, &[10.0, 10.0]),
            Ok(1)
        );
        assert_eq!(
            linear_discriminant_decode(&data, 6, 2, &labels, &[0.0, 0.1]),
            Ok(0)
        );
    }

    #[test]
    fn test_lda_boundary_is_the_midpoint_for_equal_classes() {
        // Means 2 and 8: the boundary is 5, wherever the origin lies.
        for shift in [-40.0, 0.0, 1000.0] {
            let data: Vec<f64> = [1.0, 2.0, 3.0, 7.0, 8.0, 9.0]
                .iter()
                .map(|x| x + shift)
                .collect();
            let labels = [4_i64, 4, 4, 6, 6, 6];
            let decode = |x: f64| linear_discriminant_decode(&data, 6, 1, &labels, &[x + shift]);
            assert_eq!(decode(2.0), Ok(4));
            assert_eq!(decode(4.99), Ok(4));
            assert_eq!(decode(5.01), Ok(6));
        }
    }

    #[test]
    fn test_lda_larger_class_moves_the_boundary() {
        // Eight points of mean 0, two of mean 4, variance 1: 2 + ln(8 / 2) / 4.
        let data = [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 3.0, 5.0];
        let labels = [0_i64, 0, 0, 0, 0, 0, 0, 0, 1, 1];
        let boundary = 2.0 + 4.0_f64.ln() / 4.0;
        let decode = |x: f64| linear_discriminant_decode(&data, 10, 1, &labels, &[x]);
        assert_eq!(decode(boundary - 0.001), Ok(0));
        assert_eq!(decode(boundary + 0.001), Ok(1));
    }

    #[test]
    fn test_lda_single_class() {
        let data = vec![1.0, 2.0, 3.0, 4.0];
        let labels = vec![5_i64, 5];
        let test = vec![2.0, 3.0];
        assert_eq!(
            linear_discriminant_decode(&data, 2, 2, &labels, &test),
            Ok(5)
        );
    }

    #[test]
    fn test_lda_empty() {
        assert_eq!(linear_discriminant_decode(&[], 0, 0, &[], &[]), Ok(0));
        // Without features only the sizes of the classes speak.
        assert_eq!(
            linear_discriminant_decode(&[], 3, 0, &[4, 7, 7], &[]),
            Ok(7)
        );
    }

    #[test]
    fn test_lda_refuses_a_singular_covariance() {
        // One feature twice with the variance 2^60: the added 1e-8 is lost.
        let spread = 2.0_f64.powi(30);
        let pair = [-spread, -spread, spread, spread];
        let data = [pair, pair].concat();
        let refused = linear_discriminant_decode(&data, 4, 2, &[0, 0, 1, 1], &[0.0, 0.0]);
        assert!(refused.unwrap_err().contains("not positive definite"));
    }

    // ── naive_bayes_decode ──────────────────────────────────────────

    #[test]
    fn test_nb_separable() {
        #[rustfmt::skip]
        let data = vec![
            0.0, 0.0,
            0.1, 0.1,
            -0.1, -0.1,
            10.0, 10.0,
            10.1, 10.1,
            9.9, 9.9,
        ];
        let labels = vec![0_i64, 0, 0, 1, 1, 1];
        let test_0 = vec![0.2, 0.2];
        let test_1 = vec![9.8, 9.8];
        assert_eq!(naive_bayes_decode(&data, 6, 2, &labels, &test_0), 0);
        assert_eq!(naive_bayes_decode(&data, 6, 2, &labels, &test_1), 1);
    }

    #[test]
    fn test_nb_single_class() {
        let data = vec![1.0, 2.0];
        let labels = vec![7_i64];
        assert_eq!(naive_bayes_decode(&data, 1, 2, &labels, &[1.0, 2.0]), 7);
        assert_eq!(naive_bayes_decode(&[], 0, 2, &[], &[1.0, 2.0]), 0);
    }

    #[test]
    fn test_nb_narrow_class_wins_near_the_common_mean() {
        // Variances 1 and 4 around the mean 0 part at sqrt(8 ln(2) / 3).
        let boundary = (8.0 * 2.0_f64.ln() / 3.0).sqrt();
        let decode =
            |x: f64| naive_bayes_decode(&[-1.0, 1.0, -2.0, 2.0], 4, 1, &[3, 3, 5, 5], &[x]);
        for side in [-1.0, 1.0] {
            assert_eq!(decode(side * (boundary - 0.001)), 3);
            assert_eq!(decode(side * (boundary + 0.001)), 5);
        }
    }

    #[test]
    fn test_nb_agrees_with_lda_simple() {
        // For well-separated Gaussian data, NB and LDA should agree
        #[rustfmt::skip]
        let data = vec![
            -5.0, -5.0,
            -4.9, -5.1,
            5.0, 5.0,
            5.1, 4.9,
        ];
        let labels = vec![0_i64, 0, 1, 1];
        let test = vec![4.0, 4.0];
        let lda = linear_discriminant_decode(&data, 4, 2, &labels, &test).unwrap();
        let nb = naive_bayes_decode(&data, 4, 2, &labels, &test);
        assert_eq!(lda, nb, "well-separated → both predict same class");
    }

    // ── solve_spd ───────────────────────────────────────────────────

    #[test]
    fn test_solve_spd_2x2() {
        // [2 1; 1 3] x = [5; 10] → x = [1, 3]  (matrix is SPD)
        let a = vec![2.0, 1.0, 1.0, 3.0];
        let b = vec![5.0, 10.0];
        let x = solve_spd(&a, &b, 2, 1).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-10);
        assert!((x[1] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_solve_spd_multi_rhs() {
        // diag(2, 4) X = [[2, 4]; [4, 8]] → X = [[1, 2]; [1, 2]] (row-major)
        let a = vec![2.0, 0.0, 0.0, 4.0];
        let b = vec![2.0, 4.0, 4.0, 8.0];
        let x = solve_spd(&a, &b, 2, 2).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-10); // X[0,0]
        assert!((x[1] - 2.0).abs() < 1e-10); // X[0,1]
        assert!((x[2] - 1.0).abs() < 1e-10); // X[1,0]
        assert!((x[3] - 2.0).abs() < 1e-10); // X[1,1]
    }

    #[test]
    fn test_solve_spd_refuses_an_indefinite_matrix() {
        assert_eq!(solve_spd(&[0.0, 1.0, 1.0, 0.0], &[1.0, 1.0], 2, 1), None);
    }
}
