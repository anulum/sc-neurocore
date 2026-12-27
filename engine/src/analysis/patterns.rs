// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike directionality, ordering, and higher-order patterns

use rayon::prelude::*;

/// The sorted spike times inside the recording.
fn in_window(times: &[f64], t_start: f64, t_end: f64) -> Result<Vec<f64>, String> {
    let length = t_end - t_start;
    if length.is_nan() || length <= 0.0 {
        return Err("t_end must be later than t_start".to_string());
    }
    if !times.iter().all(|t| t.is_finite()) {
        return Err("spike times must be finite".to_string());
    }
    let mut kept: Vec<f64> = times
        .iter()
        .copied()
        .filter(|t| (t_start..=t_end).contains(t))
        .collect();
    kept.sort_unstable_by(f64::total_cmp);
    Ok(kept)
}

/// The shorter interval next to a spike. A missing neighbour is as far as the recording is long.
fn shortest_interval(train: &[f64], spike: usize, length: f64) -> f64 {
    let before = if spike > 0 {
        train[spike] - train[spike - 1]
    } else {
        length
    };
    let after = train
        .get(spike + 1)
        .map_or(length, |next| next - train[spike]);
    before.min(after)
}

/// Count the coincidences in which a sorted train comes first, minus those in which it is last.
///
/// Two spikes coincide when they are closer than half of the shortest interval next to them.
fn lead(own: &[f64], other: &[f64], length: f64) -> f64 {
    if other.is_empty() {
        return 0.0;
    }
    let mut leads = 0_i64;
    for (i, &spike) in own.iter().enumerate() {
        let after = other.partition_point(|&t| t < spike).min(other.len() - 1);
        let before = after.saturating_sub(1);
        let nearest = if spike - other[before] <= other[after] - spike {
            before
        } else {
            after
        };
        let partner = other[nearest];
        let window =
            shortest_interval(own, i, length).min(shortest_interval(other, nearest, length)) / 2.0;
        if (spike - partner).abs() < window {
            leads += i64::from(spike < partner) - i64::from(spike > partner);
        }
    }
    leads as f64
}

/// How far the first train leads the second one (Kreuz et al. 2017).
///
/// A spike of A counts 1 when it comes before its coincident spike in B, -1 when it comes after it,
/// and 0 at the same time or without a partner: equation 7 of doi:10.1088/1367-2630/aa68c3. The
/// result is the mean over the spikes of A between `t_start` and `t_end` (s): between -1 and 1,
/// above 0 when A leads, and 0 when a train has no spike. A recording that does not end after its
/// start and spike times that are not finite are refused.
pub fn spike_directionality(
    times_a: &[f64],
    times_b: &[f64],
    t_start: f64,
    t_end: f64,
) -> Result<f64, String> {
    let a = in_window(times_a, t_start, t_end)?;
    let b = in_window(times_b, t_start, t_end)?;
    Ok(lead(&a, &b, t_end - t_start) / a.len().max(1) as f64)
}

/// Spike Train Order of all pairs of trains (Kreuz et al. 2017).
///
/// For the trains `n` and `m` it is the mean over the spikes of both, where the two spikes of a
/// coincidence count 1 when that of `n` comes first and -1 when it comes last: equations 9 to 11 of
/// doi:10.1088/1367-2630/aa68c3. Returns the matrix row by row; row `n`, column `m` is above 0 when
/// `n` leads `m`, and row `m`, column `n` has the opposite sign. The input is refused as in
/// [`spike_directionality`].
pub fn spike_train_order(
    times_list: &[&[f64]],
    t_start: f64,
    t_end: f64,
) -> Result<Vec<f64>, String> {
    let trains = times_list
        .iter()
        .map(|times| in_window(times, t_start, t_end))
        .collect::<Result<Vec<_>, _>>()?;
    let n = trains.len();
    let mut order = vec![0.0_f64; n * n];
    if n < 2 {
        return Ok(order);
    }
    order
        .par_chunks_exact_mut(n)
        .zip(&trains)
        .enumerate()
        .for_each(|(i, (row, first))| {
            for (value, second) in row.iter_mut().zip(&trains[..i]) {
                let leads = lead(first, second, t_end - t_start);
                *value = 2.0 * leads / (first.len() + second.len()).max(1) as f64;
            }
        });
    for i in 0..n {
        for j in 0..i {
            order[j * n + i] = 0.0 - order[i * n + j];
        }
    }
    Ok(order)
}

/// Third-order cumulant of a train.
///
/// `C(j, k)` is the mean of `x(t) * x(t + j) * x(t + k)` over the steps `t` for which all three
/// exist, with `x` the train without its mean. Its two-dimensional Fourier transform is the
/// bispectrum (Nikias and Mendel 1993, doi:10.1109/79.221324), which is not computed here.
///
/// Returns the symmetric matrix of the lags from 0 to `max_lag - 1` row by row; 0 for a lag that the
/// train does not reach. `dt` is not used: the lags are numbers of steps.
pub fn cubic_higher_order(binary_train: &[i32], dt: f64, max_lag: usize) -> Vec<f64> {
    let _ = dt;
    let n = binary_train.len();
    let mean: f64 = binary_train.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let x: Vec<f64> = binary_train.iter().map(|&v| v as f64 - mean).collect();

    let mut c3 = vec![0.0_f64; max_lag * max_lag];
    c3.par_chunks_exact_mut(max_lag.max(1))
        .enumerate()
        .for_each(|(t1, row)| {
            for t2 in 0..max_lag {
                let valid_n = n.saturating_sub(t1.max(t2));
                if valid_n == 0 {
                    continue;
                }
                let mut sum = 0.0_f64;
                let mut k = 0;
                while k + 3 < valid_n {
                    sum += x[k] * x[k + t1] * x[k + t2];
                    sum += x[k + 1] * x[k + 1 + t1] * x[k + 1 + t2];
                    sum += x[k + 2] * x[k + 2 + t1] * x[k + 2 + t2];
                    sum += x[k + 3] * x[k + 3 + t1] * x[k + 3 + t2];
                    k += 4;
                }
                while k < valid_n {
                    sum += x[k] * x[k + t1] * x[k + t2];
                    k += 1;
                }
                row[t2] = sum / valid_n as f64;
            }
        });
    c3
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The trains and the values of the tests of PySpike, the package of the authors of the method.
    const FIRST: [f64; 3] = [100.0, 200.0, 300.0];
    const SECOND: [f64; 3] = [105.0, 205.0, 300.0];
    const THIRD: [f64; 3] = [105.0, 195.0, 500.0];

    fn assert_close(got: &[f64], wanted: &[f64]) {
        assert_eq!(got.len(), wanted.len());
        for (one, other) in got.iter().zip(wanted) {
            assert!((one - other).abs() < 1e-12, "{got:?} is not {wanted:?}");
        }
    }

    // ── spike_directionality ────────────────────────────────────────

    #[test]
    fn directionality_has_the_published_values() {
        // Two of three spikes lead and the third pair is simultaneous; one lead and one lag cancel.
        let direction = |a, b| spike_directionality(a, b, 0.0, 1000.0).unwrap();
        assert_close(&[direction(&FIRST, &SECOND)], &[2.0 / 3.0]);
        assert_close(&[direction(&SECOND, &FIRST)], &[-2.0 / 3.0]);
        assert_eq!(direction(&FIRST, &THIRD), 0.0);
    }

    #[test]
    fn only_coincident_spikes_count() {
        // Half of the interval of 0.1 beside the partner is 0.05: a gap of 0.1 is too long, one of
        // 0.01 is not.
        let direction = |b: &[f64]| spike_directionality(&[0.5], b, 0.0, 1.0).unwrap();
        assert_eq!(direction(&[0.6, 0.7]), 0.0);
        assert_eq!(direction(&[0.3, 0.4]), 0.0);
        assert_eq!(direction(&[0.51, 0.9]), 1.0);
        assert_eq!(direction(&[0.1, 0.49]), -1.0);
        // Without a second spike the window is half of the recording.
        assert_eq!(direction(&[0.99]), 1.0);
        assert_eq!(direction(&[1.0]), 0.0);
    }

    #[test]
    fn the_mean_is_over_the_first_train() {
        // One spike before one of four.
        let (one, four) = ([0.5], [0.9, 0.2, 0.51, 0.7]);
        assert_eq!(spike_directionality(&one, &four, 0.0, 1.0), Ok(1.0));
        assert_eq!(spike_directionality(&four, &one, 0.0, 1.0), Ok(-0.25));
    }

    #[test]
    fn spikes_outside_of_the_recording_do_not_count() {
        let (a, b) = ([1.52, 0.5], [1.51, 0.51]);
        assert_eq!(spike_directionality(&a, &b, 0.0, 1.0), Ok(1.0));
        assert_eq!(spike_directionality(&a, &b, 0.0, 2.0), Ok(0.0));
        assert_eq!(spike_directionality(&a, &b, 0.0, 0.1), Ok(0.0));
    }

    #[test]
    fn silent_trains_have_no_order() {
        let (silent, active): (&[f64], &[f64]) = (&[], &[0.1]);
        for (a, b) in [(silent, active), (active, silent), (silent, silent)] {
            assert_eq!(spike_directionality(a, b, 0.0, 1.0), Ok(0.0));
            assert_eq!(spike_train_order(&[a, b], 0.0, 1.0), Ok(vec![0.0; 4]));
        }
    }

    #[test]
    fn the_recording_and_the_times_are_checked() {
        let later = Err("t_end must be later than t_start".to_string());
        let finite = Err("spike times must be finite".to_string());
        for t_end in [0.0, -1.0, f64::NAN] {
            assert_eq!(spike_directionality(&[0.1], &[0.1], 0.0, t_end), later);
        }
        assert_eq!(spike_directionality(&[f64::NAN], &[0.1], 0.0, 1.0), finite);
        assert_eq!(
            spike_directionality(&[0.1], &[f64::INFINITY], 0.0, 1.0),
            finite
        );
        assert!(spike_train_order(&[&[0.1]], 0.0, 0.0).is_err());
        assert!(spike_train_order(&[&[0.1], &[f64::NAN]], 0.0, 1.0).is_err());
    }

    // ── spike_train_order ───────────────────────────────────────────

    #[test]
    fn the_order_of_three_trains_has_the_published_values() {
        let order = spike_train_order(&[&FIRST, &SECOND, &THIRD], 0.0, 1000.0).unwrap();
        let sums = [0.0, 2.0, 0.0, -2.0, 0.0, -1.0, 0.0, 1.0, 0.0];
        assert_close(&order, &sums.map(|sum| sum / 3.0));
    }

    #[test]
    fn the_order_is_a_mean_over_the_spikes_of_both_trains() {
        // One coincidence, two of the five spikes.
        let order = spike_train_order(&[&[0.5], &[0.2, 0.51, 0.7, 0.9]], 0.0, 1.0).unwrap();
        assert_close(&order, &[0.0, 0.4, -0.4, 0.0]);
    }

    #[test]
    fn fewer_than_two_trains_have_no_pair() {
        assert_eq!(spike_train_order(&[], 0.0, 1.0), Ok(vec![]));
        assert_eq!(spike_train_order(&[&[0.1]], 0.0, 1.0), Ok(vec![0.0]));
    }

    // ── cubic_higher_order ──────────────────────────────────────────

    #[test]
    fn the_cumulant_has_the_values_by_hand() {
        // Without its mean the train is (-1, -1, -1, 3) / 4. C(0, 1) is the mean of -1, -1 and 3
        // over 64, C(1, 1) that of -1, -1 and -9, C(1, 2) that of -1 and 3.
        let c3 = cubic_higher_order(&[0, 0, 0, 1], 0.001, 5);
        let (c00, c01, c02, c03) = (24.0 / 256.0, 1.0 / 192.0, 2.0 / 128.0, 3.0 / 64.0);
        let (c11, c12, c13) = (-11.0 / 192.0, 2.0 / 128.0, 3.0 / 64.0);
        let (c22, c23, c33) = (-10.0 / 128.0, 3.0 / 64.0, -9.0 / 64.0);
        #[rustfmt::skip]
        let wanted = [
            c00, c01, c02, c03, 0.0,
            c01, c11, c12, c13, 0.0,
            c02, c12, c22, c23, 0.0,
            c03, c13, c23, c33, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert_close(&c3, &wanted);
    }

    #[test]
    fn a_constant_or_empty_train_has_no_cumulant() {
        assert_close(&cubic_higher_order(&[1; 100], 0.001, 5), &[0.0; 25]);
        assert_close(&cubic_higher_order(&[], 0.001, 5), &[0.0; 25]);
        assert!(cubic_higher_order(&[0, 1], 0.001, 0).is_empty());
    }
}
