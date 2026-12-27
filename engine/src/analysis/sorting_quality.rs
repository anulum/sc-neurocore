// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike sorting quality metrics

use std::collections::BTreeMap;

use nalgebra::DMatrix;

use super::basic;
use super::variability::histogram;

// ── helpers ─────────────────────────────────────────────────────────

/// Squared Mahalanobis distances `(x-μ)ᵀ Σ⁻¹ (x-μ)` of each row of `points`
/// (`n_pts × d`) from the cluster mean, using the regularised cluster
/// covariance `Σ`.
///
/// `Σ` is symmetric positive-definite (jitter-regularised in
/// [`covariance_matrix`]), so the quadratic form is evaluated through its
/// Cholesky factorisation — `Σ = L Lᵀ`, then `Σ X = D` is solved for the
/// centred points `D` and the distance is the column-wise dot product
/// `Dᵢᵀ Xᵢ`. The covariance is never inverted explicitly.
///
/// Features that are not finite are refused, and so is a cluster whose features depend on each other
/// so closely that rounding leaves no positive-definite covariance.
fn cluster_mahalanobis_sq(
    cluster: &[f64],
    n_cluster: usize,
    points: &[f64],
    n_pts: usize,
    d: usize,
) -> Result<Vec<f64>, String> {
    if !cluster.iter().chain(points).all(|v| v.is_finite()) {
        return Err("the features must be finite".to_string());
    }
    let mu = col_mean(cluster, n_cluster, d);
    let cov = covariance_matrix(cluster, n_cluster, d);
    let chol = DMatrix::<f64>::from_row_slice(d, d, &cov)
        .cholesky()
        .ok_or("Matrix is not positive definite")?;

    // Centred points as columns of a `d × n_pts` matrix.
    let mut diffs = DMatrix::<f64>::zeros(d, n_pts);
    for i in 0..n_pts {
        for j in 0..d {
            diffs[(j, i)] = points[i * d + j] - mu[j];
        }
    }
    let solved = chol.solve(&diffs); // Σ⁻¹ · diffs, column-wise

    let square = |i| (0..d).map(|j| diffs[(j, i)] * solved[(j, i)]).sum();
    Ok((0..n_pts).map(square).collect())
}

/// Covariance matrix (d x d) of row-major data (n x d), with regularisation.
fn covariance_matrix(data: &[f64], n: usize, d: usize) -> Vec<f64> {
    let mut mu = vec![0.0f64; d];
    for i in 0..n {
        for j in 0..d {
            mu[j] += data[i * d + j];
        }
    }
    for v in &mut mu {
        *v /= n as f64;
    }
    let mut cov = vec![0.0f64; d * d];
    for i in 0..n {
        for j in 0..d {
            let dj = data[i * d + j] - mu[j];
            for k in j..d {
                let dk = data[i * d + k] - mu[k];
                cov[j * d + k] += dj * dk;
            }
        }
    }
    let denom = (n - 1).max(1) as f64;
    for j in 0..d {
        for k in j..d {
            cov[j * d + k] /= denom;
            cov[k * d + j] = cov[j * d + k];
        }
        // Regularise diagonal
        cov[j * d + j] += 1e-8;
    }
    cov
}

/// Mean of each column.
fn col_mean(data: &[f64], n: usize, d: usize) -> Vec<f64> {
    let mut mu = vec![0.0f64; d];
    for i in 0..n {
        for j in 0..d {
            mu[j] += data[i * d + j];
        }
    }
    for v in &mut mu {
        *v /= n as f64;
    }
    mu
}

/// Squared distance between two points.
fn squared_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

/// Largest value, NaN when one of the values is so. All values are zero or more.
fn largest(values: impl Iterator<Item = f64>) -> f64 {
    values.max_by(f64::total_cmp).unwrap_or(f64::NAN)
}

/// Place of the smallest value, the first one of equal values.
fn first_smallest(values: impl Iterator<Item = f64>) -> usize {
    let smallest = values.enumerate().min_by(|a, b| a.1.total_cmp(&b.1));
    smallest.map_or(0, |(i, _)| i)
}

// ── public functions ────────────────────────────────────────────────

/// Isolation distance of a cluster (Harris et al. 2001, doi:10.1016/S0896-6273(01)00447-0).
///
/// The squared Mahalanobis distance from the cluster centre to the `n_cluster`-th nearest noise
/// spike, the radius within which there are as many noise spikes as cluster spikes. NaN for fewer
/// than two cluster spikes or fewer noise spikes than cluster spikes. Features that are not finite
/// and a covariance that is not positive definite are refused.
///
/// `cluster`: row-major `(n_cluster, n_features)`.
/// `noise`: row-major `(n_noise, n_features)`.
pub fn isolation_distance(
    cluster: &[f64],
    n_cluster: usize,
    noise: &[f64],
    n_noise: usize,
    n_features: usize,
) -> Result<f64, String> {
    if n_cluster < 2 || n_noise < n_cluster {
        return Ok(f64::NAN);
    }
    let mut mah = cluster_mahalanobis_sq(cluster, n_cluster, noise, n_noise, n_features)?;
    let (_, nth, _) = mah.select_nth_unstable_by(n_cluster - 1, f64::total_cmp);
    Ok(*nth)
}

/// Probability that a chi-squared variable with `dof` degrees of freedom exceeds `x`.
///
/// `Q(a, y)` with `a = dof / 2` and `y = x / 2`, built up from `Q(1, y) = exp(-y)` or
/// `Q(1/2, y) = erfc(√y)` by `Q(a + 1, y) = Q(a, y) + y^a exp(-y) / Γ(a + 1)`: equations 8.4.5,
/// 8.4.6 and 8.8.6 of the Digital Library of Mathematical Functions. Logarithms of the terms keep
/// them in range for many degrees of freedom.
fn chi_squared_tail(x: f64, dof: usize) -> f64 {
    let y = 0.5 * x;
    let (mut tail, mut log_term, mut a) = if dof.is_multiple_of(2) {
        ((-y).exp(), y.ln() - y, 1.0)
    } else {
        let first = (4.0 * y / std::f64::consts::PI).sqrt();
        (libm::erfc(y.sqrt()), first.ln() - y, 0.5)
    };
    while a < 0.5 * dof as f64 {
        tail += log_term.exp();
        a += 1.0;
        log_term += (y / a).ln();
    }
    tail.min(1.0)
}

/// L-ratio of a cluster. Schmitzer-Torbert et al. 2005.
///
/// The sum over the noise spikes of the probability that a spike of a normal cluster lies at least
/// as far from the centre, divided by the number of cluster spikes. NaN for fewer than two cluster
/// spikes or without noise. Refuses what [`isolation_distance`] refuses.
pub fn l_ratio(
    cluster: &[f64],
    n_cluster: usize,
    noise: &[f64],
    n_noise: usize,
    n_features: usize,
) -> Result<f64, String> {
    if n_cluster < 2 || n_noise == 0 {
        return Ok(f64::NAN);
    }
    let mah = cluster_mahalanobis_sq(cluster, n_cluster, noise, n_noise, n_features)?;
    let sum: f64 = mah
        .iter()
        .map(|&m| chi_squared_tail(m.max(0.0), n_features))
        .sum();
    Ok(sum / n_cluster as f64)
}

/// Mean silhouette of labelled points (Rousseeuw 1987, doi:10.1016/0377-0427(87)90125-7).
///
/// `s = (b - a) / max(a, b)` with `a` the mean distance to the other points of the own cluster and
/// `b` the smallest mean distance to the points of another cluster. A point that is alone in its
/// cluster has `s = 0`. The mean is 0 for fewer than two clusters.
///
/// `features`: row-major `(n, d)`. `labels`: `(n,)`.
pub fn silhouette_score(features: &[f64], n: usize, d: usize, labels: &[i64]) -> f64 {
    let mut clusters: BTreeMap<i64, Vec<&[f64]>> = BTreeMap::new();
    let point = |i: usize| &features[i * d..(i + 1) * d];
    for (i, &label) in labels.iter().enumerate() {
        clusters.entry(label).or_default().push(point(i));
    }
    if clusters.len() < 2 {
        return 0.0;
    }
    let score = |i: usize| {
        let distance = |other: &&[f64]| squared_distance(point(i), other).sqrt();
        let (mut own, mut nearest) = (0.0, f64::INFINITY);
        for (&label, points) in &clusters {
            let total: f64 = points.iter().map(distance).sum();
            if label != labels[i] {
                nearest = f64::min(nearest, total / points.len() as f64);
            } else if points.len() > 1 {
                own = total / (points.len() - 1) as f64;
            } else {
                return 0.0;
            }
        }
        (nearest - own) / own.max(nearest).max(1e-30)
    };
    (0..n).map(score).sum::<f64>() / n as f64
}

/// Sensitivity index d' between two clusters (Green & Swets 1966).
///
/// The points are projected on the line through the two cluster means, and the distance of the means
/// is divided by the root of the mean of the two variances there. 0 for equal means, infinite for
/// different means without any spread along the line, NaN when a cluster has no points.
///
/// Both are row-major `(n, d)`.
pub fn d_prime(cluster_a: &[f64], n_a: usize, cluster_b: &[f64], n_b: usize, d: usize) -> f64 {
    if n_a == 0 || n_b == 0 {
        return f64::NAN;
    }
    let (mean_a, mean_b) = (col_mean(cluster_a, n_a, d), col_mean(cluster_b, n_b, d));
    let distance = squared_distance(&mean_a, &mean_b).sqrt();
    if distance < 1e-30 {
        return 0.0;
    }
    let along = mean_a.iter().zip(&mean_b).map(|(a, b)| (b - a) / distance);
    let direction: Vec<f64> = along.collect();
    let variance = |points: &[f64], n: usize| {
        let project = |point: &[f64]| -> f64 {
            let products = point.iter().zip(&direction).map(|(x, u)| x * u);
            products.sum()
        };
        let line: Vec<f64> = points.chunks_exact(d).map(project).collect();
        let mean = line.iter().sum::<f64>() / n as f64;
        line.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64
    };
    let pooled_std = (0.5 * (variance(cluster_a, n_a) + variance(cluster_b, n_b))).sqrt();
    if pooled_std > 1e-30 {
        distance / pooled_std
    } else {
        f64::INFINITY
    }
}

/// Fraction of the inter-spike intervals that are shorter than the refractory period.
///
/// It is the raw fraction. The share of foreign spikes that Hill et al. (2011,
/// doi:10.1523/JNEUROSCI.0971-11.2011) estimate from the same intervals also needs the firing rate
/// and the length of the recording. An interval of just the refractory period is no violation. 0 for
/// fewer than two spikes, NaN for a time step that is not above zero.
pub fn isi_violation_rate(binary_train: &[i32], dt: f64, refractory_ms: f64) -> f64 {
    if dt.is_nan() || dt <= 0.0 {
        return f64::NAN;
    }
    // Whole steps times dt: a difference of two spike times is off in its last digits.
    let intervals = basic::isi(binary_train, 1.0);
    if intervals.is_empty() {
        return 0.0;
    }
    let limit = refractory_ms / 1000.0 * (1.0 - 1e-9);
    let violations = intervals.iter().filter(|&&steps| steps * dt < limit);
    violations.count() as f64 / intervals.len() as f64
}

/// Fraction of the recording in which a unit fires at all.
///
/// The recording is cut into `n_bins` equal parts, or one part per sample of a shorter train, and
/// the parts with a spike are counted. 0 for an empty train and without parts.
pub fn presence_ratio(binary_train: &[i32], n_bins: usize) -> f64 {
    let samples = binary_train.len();
    let parts = n_bins.min(samples);
    if parts == 0 {
        return 0.0;
    }
    let spikes = (0..samples).filter(|&i| binary_train[i] > 0);
    let mut occupied: Vec<usize> = spikes.map(|i| i * parts / samples).collect();
    occupied.dedup();
    occupied.len() as f64 / parts as f64
}

/// A histogram smoothed with a Gaussian of three bins, which ends after twelve; the histogram is
/// mirrored at both ends.
fn smoothed(counts: &[usize]) -> Vec<f64> {
    let gaussian = |k: i32| (-0.5 * (f64::from(k) / 3.0).powi(2)).exp();
    let weights: Vec<f64> = (0..=12).map(gaussian).collect();
    let total = weights[0] + 2.0 * weights[1..].iter().sum::<f64>();
    let period = 2 * counts.len();
    let count = |i: usize| counts[(i % period).min(period - 1 - i % period)] as f64;
    (0..counts.len())
        .map(|i| {
            let around = (1..=12).map(|k| {
                let before = i + period - k % period;
                weights[k] * (count(before) + count(i + k))
            });
            (weights[0] * count(i) + around.sum::<f64>()) / total
        })
        .collect()
}

/// Estimate of the fraction of spikes that were too small to be detected.
///
/// Hill et al. (2011, doi:10.1523/JNEUROSCI.0971-11.2011) fit a normal distribution to the
/// amplitudes and take its part below the detection threshold. This is the variant without a fit of
/// the Allen Institute's `ecephys_spike_sorting`, which only assumes that the amplitudes are spread
/// symmetrically about their mode: the histogram is smoothed, the bin above the mode with the height
/// of the lowest bin is found, and the area `m` from there upwards stands for the part that is
/// missing below. The result is `m / (n + m)` for the area `n` of all detected spikes.
///
/// It lies between 0 and 0.5; 0.5 means that half of the spikes or more are missing. NaN for fewer
/// than ten spikes, an amplitude that is not finite and no bins.
pub fn amplitude_cutoff(amplitudes: &[f64], bins: usize) -> f64 {
    if amplitudes.len() < 10 || bins == 0 || !amplitudes.iter().all(|v| v.is_finite()) {
        return f64::NAN;
    }
    let height = smoothed(&histogram(amplitudes, bins));
    let upper = &height[first_smallest(height.iter().map(|h| -h))..];
    let opposite = first_smallest(upper.iter().map(|h| (h - height[0]).abs()));
    let missing: f64 = upper[opposite..].iter().sum();
    missing / (height.iter().sum::<f64>() + missing)
}

/// Signal-to-noise ratio of spike waveforms, `(max(W) - min(W)) / (2 SD)` with `W` the mean waveform
/// and `SD` the standard deviation of all samples about it.
///
/// This is the definition of Suner et al. (2005, doi:10.1109/TNSRE.2005.857687) as Kelly et al.
/// (2007, doi:10.1523/JNEUROSCI.4906-06.2007) write it down. Infinite for equal waveforms without
/// noise. NaN for fewer than two waveforms, for flat ones without noise and for ones without samples.
///
/// `waveforms`: row-major `(n_spikes, n_samples)`.
pub fn snr(waveforms: &[f64], n_spikes: usize, n_samples: usize) -> f64 {
    if n_spikes < 2 || n_samples == 0 {
        return f64::NAN;
    }
    let mean = col_mean(waveforms, n_spikes, n_samples);
    let highest = mean.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lowest = mean.iter().copied().fold(f64::INFINITY, f64::min);
    let amplitude = highest - lowest;
    let rows = waveforms.chunks_exact(n_samples);
    let squares: f64 = rows.map(|row| squared_distance(row, &mean)).sum();
    let noise_std = (squares / waveforms.len() as f64).sqrt();
    if noise_std >= 1e-30 {
        amplitude / (2.0 * noise_std)
    } else if amplitude > 0.0 {
        f64::INFINITY
    } else {
        f64::NAN
    }
}

/// Mean share of the `k` nearest neighbours of a cluster's spikes that belong to the cluster too.
///
/// This is the hit rate of the Allen Institute's `ecephys_spike_sorting`, after the isolation of
/// Chung et al. (2017, doi:10.1016/j.neuron.2017.08.030), who compare two clusters at a time with
/// equally many spikes of each. Here a larger noise set lowers the rate. The spike itself does not
/// count, and of equally distant spikes those of the cluster come first. NaN for `k` cluster spikes
/// or fewer and for a `k` of 0.
///
/// `cluster` and `noise` are row-major `(n, d)`.
pub fn nn_hit_rate(
    cluster: &[f64],
    n_c: usize,
    noise: &[f64],
    n_noise: usize,
    d: usize,
    k: usize,
) -> f64 {
    if k == 0 || n_c <= k {
        return f64::NAN;
    }
    let points = [cluster, noise].concat();
    let point = |i: usize| &points[i * d..(i + 1) * d];
    let hits = |i: usize| {
        let others = (0..n_c + n_noise).filter(|&j| j != i);
        let mut neighbours: Vec<(f64, usize)> = others
            .map(|j| (squared_distance(point(i), point(j)), j))
            .collect();
        neighbours.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        neighbours[..k].iter().filter(|(_, j)| *j < n_c).count()
    };
    (0..n_c).map(hits).sum::<usize>() as f64 / (n_c * k) as f64
}

/// How far the spike amplitude wanders during a recording.
///
/// The spikes are put in order of time and cut into `n_bins` parts of equal count, up to one spike.
/// With `m` the mean amplitudes of the parts, the result is `(max(m) - min(m)) / mean(m)`. It is a
/// measure of this library. Noise alone gives a value above 0, which falls with the number of spikes
/// per part. The amplitude is the largest absolute sample. NaN for fewer spikes than parts and
/// without parts or samples.
///
/// `waveforms`: row-major `(n_spikes, n_samples)`.
/// `timestamps`: `(n_spikes,)`.
pub fn drift_metric(
    waveforms: &[f64],
    n_spikes: usize,
    n_samples: usize,
    timestamps: &[f64],
    n_bins: usize,
) -> f64 {
    if n_bins == 0 || n_spikes < n_bins || n_samples == 0 {
        return f64::NAN;
    }
    let rows = waveforms.chunks_exact(n_samples);
    let amplitudes = rows.map(|row| largest(row.iter().map(|v| v.abs())));
    let mut spikes: Vec<(f64, f64)> = timestamps.iter().copied().zip(amplitudes).collect();
    spikes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (size, longer) = (n_spikes / n_bins, n_spikes % n_bins);
    // The first parts take the spikes that are left over, one each.
    let start = |part: usize| part * size + part.min(longer);
    let means: Vec<f64> = (0..n_bins)
        .map(|part| {
            let spikes = &spikes[start(part)..start(part + 1)];
            spikes.iter().map(|spike| spike.1).sum::<f64>() / spikes.len() as f64
        })
        .collect();
    let lowest = means.iter().copied().fold(f64::INFINITY, f64::min);
    let range = largest(means.iter().copied()) - lowest;
    if range < 1e-30 {
        return 0.0;
    }
    range / (means.iter().sum::<f64>() / n_bins as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_near(value: f64, wanted: f64) {
        assert!((value - wanted).abs() < 1e-7, "{value} is not {wanted}");
    }

    /// The cluster -1 and 1 has the variance 2, so noise at `x` is `x^2 / 2` away.
    #[test]
    fn isolation_distance_takes_as_many_noise_spikes_as_the_cluster_has() {
        let distance = isolation_distance(&[-1.0, 1.0], 2, &[3.0, -2.0, 1.0], 3, 1);
        assert_near(distance.unwrap(), 2.0);
        assert!(isolation_distance(&[1.0], 1, &[2.0], 1, 1)
            .unwrap()
            .is_nan());
        assert!(isolation_distance(&[-1.0, 1.0], 2, &[3.0], 1, 1)
            .unwrap()
            .is_nan());
    }

    /// Four spikes at a distance of 1 on two axes have the covariance 2/3. With two features the
    /// probability beyond the squared distance `x` is `exp(-x / 2)`.
    #[test]
    fn l_ratio_of_two_features_by_hand() {
        let cluster = [1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0];
        let ratio = l_ratio(&cluster, 4, &[2.0, 0.0, 0.0, 0.0], 2, 2);
        assert_near(ratio.unwrap(), ((-3.0_f64).exp() + 1.0) / 4.0);
        assert!(l_ratio(&cluster, 4, &[], 0, 2).unwrap().is_nan());
    }

    #[test]
    fn mahalanobis_distances_need_finite_and_independent_features() {
        let noise = [0.0, f64::NAN, 1.0, 1.0];
        let cluster = [1.0, 0.0, 0.0, 1.0];
        assert!(isolation_distance(&cluster, 2, &noise, 2, 2).is_err());
        assert!(l_ratio(&noise, 2, &cluster, 2, 2).is_err());
        // Beside a variance of 2^100 the regularisation of 1e-8 is lost.
        let far = 2.0_f64.powi(50);
        let line = [-far, -far, 0.0, 0.0, far, far];
        assert!(isolation_distance(&line, 3, &[0.0; 6], 3, 2).is_err());
        assert!(l_ratio(&line, 3, &cluster, 2, 2).is_err());
    }

    /// Points at 0, 2 and 10: 0 has the mean distances 2 and 10 and so 0.8, 2 has 2 and 8 and so
    /// 0.75, and 10 is alone.
    #[test]
    fn silhouette_of_three_points_by_hand() {
        let score = silhouette_score(&[0.0, 2.0, 10.0], 3, 1, &[4, 4, -1]);
        assert_near(score, (0.8 + 0.75) / 3.0);
    }

    /// The nearest of the other clusters counts: at 0 it is the one at 1 and not the one at -9.
    #[test]
    fn silhouette_takes_the_nearest_other_cluster() {
        let score = silhouette_score(&[0.0, 0.0, 1.0, 1.0, -9.0, -9.0], 6, 1, &[0, 0, 1, 1, 2, 2]);
        assert_near(score, 1.0);
        // Swapped partners: own distance 1, other distance 1/2.
        assert_near(
            silhouette_score(&[0.0, 1.0, 0.0, 1.0], 4, 1, &[0, 0, 1, 1]),
            -0.5,
        );
    }

    #[test]
    fn silhouette_needs_two_clusters() {
        assert_eq!(silhouette_score(&[1.0, 2.0], 2, 1, &[7, 7]), 0.0);
        assert_eq!(silhouette_score(&[], 0, 1, &[]), 0.0);
        assert_eq!(silhouette_score(&[3.0; 4], 4, 1, &[0, 0, 1, 1]), 0.0);
    }

    /// Means at 0 and 3, 4 and so 5 apart. On the line between them the first cluster spreads by 1,
    /// the second by 2; its spread across the line does not count.
    #[test]
    fn d_prime_by_hand() {
        let a = [-0.6, -0.8, 0.6, 0.8];
        let b = [
            3.0 - 1.2 + 8.0,
            4.0 - 1.6 - 6.0,
            3.0 + 1.2 - 8.0,
            4.0 + 1.6 + 6.0,
        ];
        assert_near(d_prime(&a, 2, &b, 2, 2), 5.0 / 2.5_f64.sqrt());
        assert_near(d_prime(&b, 2, &a, 2, 2), 5.0 / 2.5_f64.sqrt());
    }

    #[test]
    fn d_prime_without_spread_or_distance() {
        assert_eq!(d_prime(&[1.0; 4], 2, &[1.0; 4], 2, 2), 0.0);
        assert_eq!(
            d_prime(&[1.0; 4], 2, &[2.0, 1.0, 2.0, 1.0], 2, 2),
            f64::INFINITY
        );
        assert!(d_prime(&[], 0, &[1.0; 4], 2, 2).is_nan());
    }

    /// Intervals of 1, 2, 3 and 4 steps of 0.5 ms; three steps are just the refractory period.
    #[test]
    fn violations_are_shorter_than_the_refractory_period() {
        let train = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1];
        assert_eq!(isi_violation_rate(&train, 0.0005, 1.5), 0.5);
        assert_eq!(isi_violation_rate(&train, 0.0005, 0.0), 0.0);
        assert_eq!(isi_violation_rate(&train, 0.0005, 9.0), 1.0);
        assert_eq!(isi_violation_rate(&[0, 1, 0], 0.001, 1.5), 0.0);
        assert!(isi_violation_rate(&train, 0.0, 1.5).is_nan());
        assert!(isi_violation_rate(&train, f64::NAN, 1.5).is_nan());
    }

    /// An interval of three steps of 0.1 ms is 0.3 ms, also where rounding makes it shorter.
    #[test]
    fn an_interval_of_the_refractory_period_is_no_violation() {
        for start in 0..500 {
            let mut train = vec![0; start + 4];
            (train[start], train[start + 3]) = (1, 1);
            assert_eq!(isi_violation_rate(&train, 0.0001, 0.3), 0.0);
        }
    }

    /// Ten steps in four parts of 2.5 steps: the spikes lie in the first, second and last part.
    #[test]
    fn presence_ratio_cuts_the_whole_recording() {
        let train = [1, 1, 0, 1, 0, 0, 0, 0, 0, 1];
        assert_eq!(presence_ratio(&train, 4), 0.75);
        assert_eq!(presence_ratio(&train, 1), 1.0);
        assert_eq!(presence_ratio(&train, 100), 0.4);
        assert_eq!(presence_ratio(&[0; 10], 4), 0.0);
        assert_eq!(presence_ratio(&[], 4), 0.0);
        assert_eq!(presence_ratio(&train, 0), 0.0);
    }

    /// One bin of 25 spikes takes the shape of the Gaussian, and the mirror keeps all of them.
    #[test]
    fn smoothing_keeps_the_number_of_spikes() {
        let mut counts = [0; 40];
        counts[2] = 25;
        let height = smoothed(&counts);
        assert_near(height.iter().sum(), 25.0);
        // At bin 5 the Gaussian and its mirror image at bin -3 are 1 and 8/3 widths away.
        let ratio = height[5] / height[14];
        let gaussian = |x: f64| (-0.5 * x * x).exp();
        let wanted = (gaussian(1.0) + gaussian(8.0 / 3.0)) / gaussian(4.0);
        assert!(
            (ratio / wanted - 1.0).abs() < 1e-12,
            "{ratio} is not {wanted}"
        );
        // A histogram shorter than the Gaussian is mirrored again and again.
        assert_near(smoothed(&[3, 5]).iter().sum(), 8.0);
    }

    /// Amplitudes of a triangular distribution from 0 to 2, of which the lowest share is missing.
    #[test]
    fn amplitude_cutoff_finds_the_missing_share_of_a_symmetric_distribution() {
        let quantile = |p: f64| {
            if p < 0.5 {
                (2.0 * p).sqrt()
            } else {
                2.0 - (2.0 * (1.0 - p)).sqrt()
            }
        };
        for missing in [0.1, 0.2, 0.4] {
            let place = |i: i32| missing + (1.0 - missing) * (f64::from(i) + 0.5) / 20_000.0;
            let amplitudes: Vec<f64> = (0..20_000).map(|i| quantile(place(i))).collect();
            let estimate = amplitude_cutoff(&amplitudes, 500);
            assert!(
                (estimate - missing).abs() < 0.02,
                "{estimate} is not {missing}"
            );
        }
    }

    /// Falling heights have their mode in the lowest bin. Equal amplitudes lie in the middle of the
    /// histogram, and nothing is cut off there.
    #[test]
    fn amplitude_cutoff_at_its_limits() {
        let falling: Vec<f64> = (0..10)
            .flat_map(|bin| vec![f64::from(bin); 20 - 2 * bin as usize])
            .collect();
        assert_eq!(amplitude_cutoff(&falling, 10), 0.5);
        assert_eq!(amplitude_cutoff(&[4.0; 10], 100), 0.0);
        assert!(amplitude_cutoff(&[4.0; 9], 100).is_nan());
        assert!(amplitude_cutoff(&[4.0; 10], 0).is_nan());
        assert!(amplitude_cutoff(&[f64::NAN; 10], 100).is_nan());
    }

    /// The mean waveform goes from -4 to 2, and each sample is 1 away from it.
    #[test]
    fn snr_by_hand() {
        let waveforms = [1.0, -5.0, 3.0, -1.0, -3.0, 1.0];
        assert_near(snr(&waveforms, 2, 3), 3.0);
        assert_eq!(snr(&[0.0, 1.0, 0.0, 1.0], 2, 2), f64::INFINITY);
        assert!(snr(&[1.0; 4], 2, 2).is_nan());
        assert!(snr(&[0.0, 1.0], 1, 2).is_nan());
        assert!(snr(&[], 2, 0).is_nan());
    }

    /// Cluster at 0, 1 and 5, noise at 6 and 20. The two nearest of 0 are 1 and 5, those of 1 are 0
    /// and 5, and those of 5 are 6 and 1.
    #[test]
    fn hit_rate_is_the_mean_share_of_the_neighbours() {
        let (cluster, noise) = ([0.0, 1.0, 5.0], [6.0, 20.0]);
        assert_near(nn_hit_rate(&cluster, 3, &noise, 2, 1, 2), 5.0 / 6.0);
        assert_near(nn_hit_rate(&cluster, 3, &noise, 2, 1, 1), 2.0 / 3.0);
        assert_near(nn_hit_rate(&cluster, 3, &[], 0, 1, 2), 1.0);
        assert!(nn_hit_rate(&cluster, 3, &noise, 2, 1, 3).is_nan());
        assert!(nn_hit_rate(&cluster, 3, &noise, 2, 1, 0).is_nan());
    }

    /// Amplitudes 1 to 7 in order of time in three parts: 1 2 3, 4 5 and 6 7.
    #[test]
    fn drift_uses_all_spikes_in_order_of_time() {
        let waveforms = [
            0.5, -7.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0, -4.0, 1.0, 5.0, 0.0, 0.0, 6.0,
        ];
        let times = [7.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mean = (2.0 + 4.5 + 6.5) / 3.0;
        assert_near(drift_metric(&waveforms, 7, 2, &times, 3), 4.5 / mean);
        assert_eq!(drift_metric(&waveforms, 7, 2, &times, 1), 0.0);
        assert_eq!(drift_metric(&[0.0; 14], 7, 2, &times, 3), 0.0);
    }

    #[test]
    fn drift_of_useless_input() {
        let times = [1.0, 2.0];
        assert!(drift_metric(&[1.0, 2.0], 2, 1, &times, 3).is_nan());
        assert!(drift_metric(&[1.0, 2.0], 2, 1, &times, 0).is_nan());
        assert!(drift_metric(&[], 2, 0, &times, 1).is_nan());
        assert!(drift_metric(&[1.0, f64::NAN], 2, 1, &times, 2).is_nan());
    }

    #[test]
    fn test_cluster_mahalanobis_sq_matches_dense() {
        // 4-point 2-D cluster; the Cholesky-solve helper must equal the
        // closed-form `diffᵀ Σ⁻¹ diff` using the 2×2 analytic inverse.
        let cluster = vec![0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 2.0];
        let point = vec![5.0, 3.0];
        let mah = cluster_mahalanobis_sq(&cluster, 4, &point, 1, 2).unwrap();

        let cov = covariance_matrix(&cluster, 4, 2);
        let (a, b, c, dd) = (cov[0], cov[1], cov[2], cov[3]);
        let det = a * dd - b * c;
        let mu = col_mean(&cluster, 4, 2);
        let (dx, dy) = (point[0] - mu[0], point[1] - mu[1]);
        // Σ⁻¹ = (1/det) [[dd, -b], [-c, a]]
        let ref_mah = (dx * (dd * dx - b * dy) + dy * (-c * dx + a * dy)) / det;
        assert!(
            (mah[0] - ref_mah).abs() < 1e-9,
            "mah={} ref={}",
            mah[0],
            ref_mah
        );
    }

    #[test]
    fn test_cluster_mahalanobis_sq_centre_is_zero() {
        // The cluster mean has zero Mahalanobis distance from itself.
        let cluster = vec![1.0, 4.0, 3.0, 4.0, 1.0, 8.0, 3.0, 8.0];
        let centre = vec![2.0, 6.0]; // column means
        let mah = cluster_mahalanobis_sq(&cluster, 4, &centre, 1, 2).unwrap();
        assert!(
            mah[0].abs() < 1e-9,
            "centre distance {} should be ~0",
            mah[0]
        );
    }
}
