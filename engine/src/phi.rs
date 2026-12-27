// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Phi* integrated information estimation in Rust

//! Integrated information of a time series after Barrett and Seth (2011),
//! doi:10.1371/journal.pcbi.1001052, under the Gaussian assumption.

use nalgebra::DMatrix;

const JITTER: f64 = 1e-10;
const MOST_CHANNELS: usize = 32;
const NO_ENTROPY: &str =
    "the entropy of a part is not above zero, so the cuts cannot be compared: \
     take larger units or wider bins, and leave out channels that repeat others";

/// Integrated information (nats) of the channels `data[channel][step]`.
///
/// A cut divides the channels into two parts and loses
/// `phi = I(past; present) - sum_k I(past_k; present_k)` for states `tau` steps apart. The result
/// is `phi` of the cut with the smallest `phi / K`, where `K` is the smaller entropy of the two
/// parts (equations 0.28 to 0.34 of the paper), and 0 where the parts tell more than the whole.
/// Every one of the `2^(n - 1) - 1` cuts is tried.
///
/// Fewer than two channels, `2 tau` steps or fewer and a channel that does not vary give 0. A lag
/// of 0, values that are not finite, more than 32 channels and, for more than two channels, a part
/// without an entropy above zero are refused.
pub fn phi_star(data: &[Vec<f64>], tau: usize) -> Result<f64, String> {
    if tau == 0 {
        return Err("tau must be a positive integer, got 0".into());
    }
    if data.iter().flatten().any(|value| !value.is_finite()) {
        return Err("the data must hold finite numbers".into());
    }
    let n = data.len();
    if n > MOST_CHANNELS {
        return Err(format!(
            "at most {MOST_CHANNELS} channels can be cut in every way, got {n}"
        ));
    }
    let t = data.first().map_or(0, Vec::len);
    let constant = |channel: &Vec<f64>| channel.iter().all(|value| *value == channel[0]);
    if n < 2 || t <= tau.saturating_mul(2) || data.iter().any(constant) {
        return Ok(0.0);
    }

    let past = data.iter().map(|channel| channel[..t - tau].to_vec());
    let present = data.iter().map(|channel| channel[tau..].to_vec());
    let lagged = covariance_matrix(&past.chain(present).collect::<Vec<_>>(), JITTER);
    let own = covariance_matrix(data, JITTER);
    let channels: Vec<usize> = (0..n).collect();
    let whole = information(&lagged, &channels);

    let (mut smallest, mut weakest) = (f64::INFINITY, 0.0);
    for cut in 1..1_u64 << (n - 1) {
        // Bit c - 1 of the cut puts channel c into the second part; channel 0 stays in the first.
        let (second, first): (Vec<usize>, Vec<usize>) =
            channels.iter().partition(|&&c| ((2 * cut) >> c) & 1 == 1);
        let phi = whole - information(&lagged, &first) - information(&lagged, &second);
        let (h1, h2) = (entropy(&own, &first), entropy(&own, &second));
        // Two channels have a single cut, which needs no scale.
        let scale = if n > 2 { h1.min(h2) } else { 1.0 };
        if phi.is_nan() || (n > 2 && (h1 + h2).is_nan()) || scale <= 0.0 {
            return Err(NO_ENTROPY.into());
        }
        if phi / scale < smallest {
            (smallest, weakest) = (phi / scale, phi);
        }
    }
    Ok(weakest.max(0.0))
}

/// The rows and columns `rows` of a matrix.
fn block(matrix: &[Vec<f64>], rows: &[usize]) -> Vec<Vec<f64>> {
    let row = |&i: &usize| rows.iter().map(|&j| matrix[i][j]).collect();
    rows.iter().map(row).collect()
}

/// Gaussian mutual information (nats) between the past and the present of the channels `part`.
///
/// The first half of the rows of `lagged` holds the past, the second the present. The sums of
/// logarithms stay finite where the determinants of many channels underflow.
fn information(lagged: &[Vec<f64>], part: &[usize]) -> f64 {
    let present: Vec<usize> = part.iter().map(|c| c + lagged.len() / 2).collect();
    let both = [part, &present[..]].concat();
    let logdet = |rows: &[usize]| logdet_spd(&block(lagged, rows));
    0.5 * (logdet(part) + logdet(&present) - logdet(&both))
}

/// Differential entropy (nats) of a Gaussian with the covariance of the channels `part`.
fn entropy(own: &[Vec<f64>], part: &[usize]) -> f64 {
    let turn = std::f64::consts::TAU * std::f64::consts::E;
    0.5 * (part.len() as f64 * turn.ln() + logdet_spd(&block(own, part)))
}

/// Compute covariance matrix with regularization.
fn covariance_matrix(data: &[Vec<f64>], eps: f64) -> Vec<Vec<f64>> {
    let n = data.len();
    if n == 0 {
        return vec![];
    }
    let t = data[0].len();
    if t == 0 {
        return vec![vec![eps; n]; n];
    }

    // Compute means
    let means: Vec<f64> = data
        .iter()
        .map(|ch| ch.iter().sum::<f64>() / t as f64)
        .collect();

    // Compute covariance
    let mut cov = vec![vec![0.0; n]; n];
    let t_f = t as f64;
    let denom = (t_f - 1.0).max(1.0);

    for i in 0..n {
        for j in 0..=i {
            let dot = crate::simd::dot_f64_dispatch(&data[i], &data[j]);
            let val = (dot - t_f * means[i] * means[j]) / denom;
            cov[i][j] = val;
            cov[j][i] = val;
        }
        cov[i][i] += eps; // regularize diagonal
    }
    cov
}

/// Natural log-determinant from a Cholesky factor, NaN unless the matrix is positive definite.
fn logdet_spd(matrix: &[Vec<f64>]) -> f64 {
    let n = matrix.len();
    let flat: Vec<f64> = matrix.iter().flatten().copied().collect();
    match DMatrix::<f64>::from_row_slice(n, n, &flat).cholesky() {
        Some(factor) => 2.0 * factor.l().diagonal().iter().map(|x| x.ln()).sum::<f64>(),
        None => f64::NAN,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pseudo-random numbers of unit variance, evenly spread.
    fn noise(seed: u64, steps: usize) -> Vec<f64> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5) * 12.0_f64.sqrt()
        };
        (0..steps).map(|_| next()).collect()
    }

    /// A channel that follows `source` one step later with the correlation 0.6.
    fn follower(source: &[f64], seed: u64) -> Vec<f64> {
        let own = noise(seed, source.len());
        let step = |i: usize| 0.8 * own[i] + if i > 0 { 0.6 * source[i - 1] } else { 0.0 };
        (0..source.len()).map(step).collect()
    }

    /// The information of the pair is `-ln(1 - 0.36) / 2`. The error of an estimated coefficient
    /// is `1 / sqrt(steps)`, which gives 0.005 for the information.
    #[test]
    fn two_channels_have_one_cut() {
        let a = noise(1, 20_000);
        let b = follower(&a, 2);
        let phi = phi_star(&[a, b], 1).unwrap();
        assert!((phi - 0.2231).abs() < 0.02, "{phi}");
    }

    /// The third channel can be cut off without a loss, wherever it stands.
    #[test]
    fn a_channel_of_its_own_leaves_nothing_to_integrate() {
        let a = noise(1, 20_000);
        let (b, c) = (follower(&a, 2), noise(3, 20_000));
        for data in [
            [a.clone(), b.clone(), c.clone()],
            [a.clone(), c.clone(), b.clone()],
            [c, a, b],
        ] {
            assert!(phi_star(&data, 1).unwrap() < 0.002);
        }
    }

    /// Two pairs that alternate in the order of the channels.
    #[test]
    fn parts_need_not_be_neighbours() {
        let (a, b) = (noise(1, 20_000), noise(2, 20_000));
        let (c, d) = (follower(&a, 3), follower(&b, 4));
        assert!(phi_star(&[a, b, c, d], 1).unwrap() < 0.002);
    }

    #[test]
    fn systems_without_a_past_or_a_change_give_zero() {
        assert_eq!(phi_star(&[noise(1, 9)], 1), Ok(0.0));
        assert_eq!(phi_star(&[], 1), Ok(0.0));
        assert_eq!(phi_star(&[noise(1, 4), noise(2, 4)], 2), Ok(0.0));
        let a = noise(1, 50);
        let b = follower(&a, 2);
        assert_eq!(phi_star(&[a, b, vec![3.0; 50]], 1), Ok(0.0));
    }

    #[test]
    fn unusable_data_are_refused() {
        let data = [noise(1, 50), noise(2, 50), noise(3, 50)];
        assert!(phi_star(&data, 0).unwrap_err().starts_with("tau must be"));
        let small = data
            .each_ref()
            .map(|c| c.iter().map(|x| 0.1 * x).collect::<Vec<_>>());
        assert_eq!(phi_star(&small, 1).unwrap_err(), NO_ENTROPY);
        assert!(phi_star(&small[..2], 1).is_ok());
        assert!(phi_star(&vec![data[0].clone(); 33], 1)
            .unwrap_err()
            .ends_with("got 33"));
        let [mut a, b, _] = data;
        a[7] = f64::NAN;
        assert!(phi_star(&[a, b], 1).unwrap_err().contains("finite"));
    }

    #[test]
    fn a_matrix_that_is_not_positive_definite_has_no_logdet() {
        assert!(logdet_spd(&[vec![1.0, 2.0], vec![2.0, 1.0]]).is_nan());
    }

    #[test]
    fn test_logdet_spd_diagonal() {
        // log|diag(2, 8)| = log 16
        let m = vec![vec![2.0, 0.0], vec![0.0, 8.0]];
        assert!((logdet_spd(&m) - 16.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_logdet_spd_matches_dense() {
        // SPD matrix; compare against a direct ln(det) reference.
        let m = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.2],
            vec![0.5, 0.2, 2.0],
        ];
        let det: f64 = 4.0 * (3.0 * 2.0 - 0.2 * 0.2) - 1.0 * (1.0 * 2.0 - 0.2 * 0.5)
            + 0.5 * (1.0 * 0.2 - 3.0 * 0.5);
        assert!((logdet_spd(&m) - det.ln()).abs() < 1e-10);
    }
}
