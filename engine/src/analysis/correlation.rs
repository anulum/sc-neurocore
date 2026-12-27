// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Cross-correlation, synchrony, and covariance measures

//! Correlation, synchrony and covariance of spike trains, with the results of the Python module
//! `spike_stats.correlation`.
//!
//! Distances between spikes are counted in whole steps: a difference of two times in seconds can fall
//! on either side of a limit, that of two whole numbers cannot. Input without a meaning is refused
//! with a message.

use rayon::prelude::*;

use super::basic::{bin_spike_train, spike_times};
use super::causality::centred;
use super::lfp::averaged_coherence;
use crate::simd::dot_f64_dispatch as dot;

/// The whole steps that fit into a duration of the same unit.
///
/// Floats cannot hold most decimal fractions, so `0.3 / 0.1` falls just short of 3. A quotient within
/// a billionth of a whole number counts as that number. A step that is not above zero and a negative
/// duration are refused.
pub(super) fn steps_within(duration: f64, step: f64) -> Result<usize, String> {
    let steps = duration / step;
    if !(step.is_finite() && step > 0.0 && steps.is_finite() && steps >= 0.0) {
        return Err(format!(
            "cannot count steps of {step:?} in {duration:?}: the duration must be a finite number \
             from zero and the step a finite number above zero"
        ));
    }
    let nearest = steps.round();
    let whole = if (steps - nearest).abs() <= 1e-9 * steps.max(nearest) {
        nearest
    } else {
        steps.floor()
    };
    Ok(whole as usize)
}

/// The samples of a train as floats.
pub(super) fn floats(train: &[i32]) -> Vec<f64> {
    train.iter().map(|&value| f64::from(value)).collect()
}

/// Normalised cross-correlogram of two spike trains.
///
/// Returns `(correlation, lags_ms)` for the whole steps from `-max_lag_ms` to `max_lag_ms`. The
/// correlation is 0 at a lag as long as the trains, and where one of them does not vary. A step that
/// is not above 0 and a negative lag are refused.
pub fn cross_correlation(
    train_a: &[i32],
    train_b: &[i32],
    max_lag_ms: f64,
    dt: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if !(dt.is_finite() && dt > 0.0) {
        return Err(format!("dt must be finite and positive, got {dt:?}"));
    }
    if !(max_lag_ms.is_finite() && max_lag_ms >= 0.0) {
        return Err(format!(
            "max_lag_ms must be finite and non-negative, got {max_lag_ms:?}"
        ));
    }
    let max_lag = steps_within(max_lag_ms, dt * 1000.0)? as isize;
    let n = train_a.len().min(train_b.len());
    let [a, b] = [train_a, train_b].map(|train| centred(&floats(&train[..n])));
    let norm = (dot(&a, &a) * dot(&b, &b)).sqrt();
    let at = |lag: isize| {
        let steps = lag.unsigned_abs();
        if norm == 0.0 || steps >= n {
            return 0.0;
        }
        let (early, late) = if lag >= 0 { (&a, &b) } else { (&b, &a) };
        dot(&early[..n - steps], &late[steps..]) / norm
    };
    let lags = -max_lag..=max_lag;
    let lags_ms = lags.clone().map(|lag| lag as f64 * dt * 1000.0).collect();
    Ok((lags.map(at).collect(), lags_ms))
}

/// Pearson correlation of every two spike trains over the steps that all of them have.
///
/// NaN in the row and the column of a train that does not vary; one empty row without trains. `dt`
/// plays no part.
pub fn pairwise_correlation(trains: &[&[i32]], dt: f64) -> Vec<Vec<f64>> {
    let _ = dt;
    let Some(steps) = trains.iter().map(|train| train.len()).min() else {
        return vec![vec![]];
    };
    let rows: Vec<Vec<f64>> = trains
        .iter()
        .map(|train| centred(&floats(&train[..steps])))
        .collect();
    let size: Vec<f64> = rows.iter().map(|row| dot(row, row).sqrt()).collect();
    let correlation =
        |i: usize, j: usize| (dot(&rows[i], &rows[j]) / (size[i] * size[j])).clamp(-1.0, 1.0);
    (0..rows.len())
        .map(|i| (0..rows.len()).map(|j| correlation(i, j)).collect())
        .collect()
}

/// For each spike the number of spikes of the other train at most `within` steps away.
fn partners<'a>(
    spikes: &'a [f64],
    other: &'a [f64],
    within: f64,
) -> impl Iterator<Item = usize> + 'a {
    spikes.iter().map(move |spike| {
        let until = other.partition_point(|&step| step <= spike + within);
        until - other.partition_point(|&step| step < spike - within)
    })
}

/// Event synchronisation of two trains (Quian Quiroga et al. 2002, equations 1 to 3).
///
/// `c / sqrt(m_a * m_b)` with `c` the number of pairs of spikes at most `tau_ms` apart, in whole
/// steps, and `m_a`, `m_b` the spikes of the trains. It is between 0 and 1 while `tau_ms` is below
/// half of the shortest interval; above that a spike can belong to several pairs. 0 when a train has
/// no spike.
pub fn event_synchronization(
    train_a: &[i32],
    train_b: &[i32],
    dt: f64,
    tau_ms: f64,
) -> Result<f64, String> {
    let within = steps_within(tau_ms, dt * 1000.0)? as f64;
    let [a, b] = [train_a, train_b].map(|train| spike_times(train, 1.0));
    if a.is_empty() || b.is_empty() {
        return Ok(0.0);
    }
    let pairs: usize = partners(&a, &b, within).sum();
    Ok(pairs as f64 / (a.len() as f64 * b.len() as f64).sqrt())
}

/// Magnitude-squared coherence of two spike trains (Welch 1967).
///
/// The spectra are averaged over half-overlapping Hann segments of `segment` samples; `None` cuts the
/// recording into eight. Independent trains give about 1 divided by the number of segments. Returns
/// `(coherence, freqs_hz)`, both empty without a segment length and with fewer than nine shared
/// samples. A segment that does not fit twice is refused.
pub fn spike_train_coherence(
    train_a: &[i32],
    train_b: &[i32],
    dt: f64,
    segment: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    averaged_coherence(&floats(train_a), &floats(train_b), dt, segment)
}

/// `(P - T) / (1 - P * T)` for the spikes of one train and the tiles around those of the other.
fn tiling_term(spikes: &[f64], other: &[f64], within: f64, steps: f64) -> f64 {
    let near = partners(spikes, other, within).filter(|&count| count > 0);
    let share = near.count() as f64 / spikes.len() as f64;
    let (mut covered, mut end) = (0.0_f64, 0.0_f64);
    for spike in other {
        // Of every tile only the part behind the tiles before it is new.
        let start = end.max(spike - within);
        end = steps.min(spike + within);
        covered += end - start;
    }
    let tiled = covered / steps;
    // Tiles over the whole recording hold every spike; the limit of the term for P = 1 is 1.
    if share * tiled == 1.0 {
        1.0
    } else {
        (share - tiled) / (1.0 - share * tiled)
    }
}

/// Spike time tiling coefficient of two trains (Cutts & Eglen 2014).
///
/// `((P_A - T_B) / (1 - P_A * T_B) + (P_B - T_A) / (1 - P_B * T_A)) / 2`: `P_A` is the share of the
/// spikes of A at most `delta_ms` away from one of B, in whole steps, and `T_A` the share of the
/// recording at most `delta_ms` away from a spike of A. A term is 1 where the tiles cover the whole
/// recording. 0 when a train has no spike, where the coefficient is not defined.
pub fn spike_time_tiling_coefficient(
    train_a: &[i32],
    train_b: &[i32],
    dt: f64,
    delta_ms: f64,
) -> Result<f64, String> {
    let within = steps_within(delta_ms, dt * 1000.0)? as f64;
    let steps = train_a.len().max(train_b.len()) as f64;
    let [a, b] = [train_a, train_b].map(|train| spike_times(train, 1.0));
    if a.is_empty() || b.is_empty() {
        return Ok(0.0);
    }
    Ok((tiling_term(&a, &b, within, steps) + tiling_term(&b, &a, within, steps)) / 2.0)
}

/// The spike counts of a train per bin.
fn binned(train: &[i32], bin_size: usize) -> Result<Vec<i64>, String> {
    if bin_size == 0 {
        return Err("bin_size must be a positive integer, got 0".to_string());
    }
    Ok(bin_spike_train(train, bin_size))
}

/// Subtract the mean from counts.
fn centred_counts(counts: &[i64]) -> Vec<f64> {
    centred(&counts.iter().map(|&count| count as f64).collect::<Vec<_>>())
}

/// Sample covariance of the spike counts of all pairs of trains.
///
/// The sum of the products over the bins divided by their number minus 1; the correlation of the
/// counts in de la Rocha et al. (2007) is made of it. The variances stand on the diagonal. No train,
/// and one shorter than two bins, are refused.
pub fn covariance_matrix(trains: &[&[i32]], bin_size: usize) -> Result<Vec<Vec<f64>>, String> {
    let counts: Vec<Vec<i64>> = trains
        .iter()
        .map(|train| binned(train, bin_size))
        .collect::<Result<_, _>>()?;
    let shortest = counts.iter().map(Vec::len).min().unwrap_or(0);
    if shortest < 2 {
        return Err("a covariance needs trains with at least two bins".to_string());
    }
    let rows: Vec<Vec<f64>> = counts
        .iter()
        .map(|row| centred_counts(&row[..shortest]))
        .collect();
    let n = rows.len();
    let covariance = |i: usize, j: usize| dot(&rows[i], &rows[j]) / (shortest - 1) as f64;
    if n == 1 {
        return Ok(vec![vec![covariance(0, 0)]]); // without the worker threads
    }
    let mut cov = vec![vec![0.0_f64; n]; n];
    cov.par_iter_mut().enumerate().for_each(|(i, row)| {
        for j in i..n {
            row[j] = covariance(i, j);
        }
    });
    for i in 0..n {
        for j in (i + 1)..n {
            cov[j][i] = cov[i][j];
        }
    }
    Ok(cov)
}

/// Sum of the normalised autocorrelation of a train over the lags after 0, in seconds.
///
/// `dt * (r(1) + ... + r(K))`, where `r(k)` is the sum of the products of the train without its mean
/// and itself `k` steps later, divided by the sum of the squares. It ends before the first negative
/// value, at the latest with the lag `max_lag_ms`. 0 for a train that does not vary.
pub fn autocorrelation_time(binary_train: &[i32], dt: f64, max_lag_ms: f64) -> Result<f64, String> {
    let max_lag = steps_within(max_lag_ms, dt * 1000.0)?;
    let x = centred(&floats(binary_train));
    let squares = dot(&x, &x);
    if squares == 0.0 {
        return Ok(0.0);
    }
    let last = max_lag.min(x.len() - 1);
    let sum: f64 = (1..=last)
        .map(|lag| dot(&x[..x.len() - lag], &x[lag..]) / squares)
        .take_while(|&r| r >= 0.0)
        .sum();
    Ok(sum * dt)
}

/// The spike counts by neuron, trial and bin, as many bins of each trial as the shortest one has.
fn counts_by_trial(
    neurons: &[Vec<Vec<i32>>],
    bin_size: usize,
) -> Result<Vec<Vec<Vec<i64>>>, String> {
    let trials = neurons.first().map_or(0, Vec::len);
    if trials == 0 || neurons.iter().any(|neuron| neuron.len() != trials) {
        return Err(
            "every neuron needs an array of trials by steps with the same trials".to_string(),
        );
    }
    let count = |neuron: &Vec<Vec<i32>>| -> Result<Vec<_>, String> {
        neuron.iter().map(|train| binned(train, bin_size)).collect()
    };
    let mut counts = neurons.iter().map(count).collect::<Result<Vec<_>, _>>()?;
    let bins = counts.iter().flatten().map(Vec::len).min().unwrap_or(0);
    counts
        .iter_mut()
        .flatten()
        .for_each(|row| row.truncate(bins));
    Ok(counts)
}

/// The spike counts of all trials of a neuron together, one value per bin.
fn totals(trials: &[Vec<i64>]) -> Vec<i64> {
    (0..trials[0].len())
        .map(|bin| trials.iter().map(|trial| trial[bin]).sum())
        .collect()
}

/// What remains of the counts of each trial after the mean over the trials is taken from every bin.
fn residuals(trials: &[Vec<i64>]) -> Vec<Vec<f64>> {
    let total = totals(trials);
    let mean = |bin: usize| total[bin] as f64 / trials.len() as f64;
    trials
        .iter()
        .map(|trial| {
            let counts = trial.iter().enumerate();
            counts
                .map(|(bin, &count)| count as f64 - mean(bin))
                .collect()
        })
        .collect()
}

/// Pearson correlation of rows without their mean: 1 on the diagonal, and 0 where a row does not
/// vary.
fn correlation_of_rows(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let size: Vec<f64> = rows.iter().map(|row| dot(row, row).sqrt()).collect();
    let n = rows.len();
    let mut corr = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        corr[i][i] = 1.0;
        for j in (i + 1)..n {
            let scale = size[i] * size[j];
            if scale > 0.0 {
                corr[i][j] = dot(&rows[i], &rows[j]) / scale;
                corr[j][i] = corr[i][j];
            }
        }
    }
    corr
}

/// Noise correlation of neurons over repeated trials (Averbeck & Lee 2006).
///
/// The correlation of what remains of the spike counts after the mean over the trials of the same
/// stimulus is taken from every neuron and bin: the variability that two neurons share. `neurons`
/// holds the trains of each neuron, one per trial; trial k is the same for all neurons. Fewer than
/// two trials, and neurons with different numbers of them, are refused.
pub fn noise_correlation(
    neurons: &[Vec<Vec<i32>>],
    bin_size: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let counts = counts_by_trial(neurons, bin_size)?;
    if counts[0].len() < 2 {
        return Err("noise_correlation needs at least two trials per neuron".to_string());
    }
    let rows: Vec<Vec<f64>> = counts
        .iter()
        .map(|trials| residuals(trials).concat())
        .collect();
    Ok(correlation_of_rows(&rows))
}

/// Correlation of the neurons' mean responses over time.
///
/// `neurons` holds the trains of each neuron, one per trial. The counts are averaged over the trials
/// first. Neurons with different numbers of trials are refused.
pub fn signal_correlation(
    neurons: &[Vec<Vec<i32>>],
    bin_size: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let counts = counts_by_trial(neurons, bin_size)?;
    // The sum over the trials: a common factor does not change a correlation.
    let responses: Vec<Vec<f64>> = counts
        .iter()
        .map(|trials| centred_counts(&totals(trials)))
        .collect();
    Ok(correlation_of_rows(&responses))
}

/// Covariance of the spike counts in windows (Kohn & Smith 2005); it is [`covariance_matrix`].
pub fn spike_count_covariance(trains: &[&[i32]], window: usize) -> Result<Vec<Vec<f64>>, String> {
    covariance_matrix(trains, window)
}

/// Joint PSTH of two neurons without the part of their rates (Aertsen et al. 1989).
///
/// For the bins `u` and `v` the mean over the trials of `n_a(u) * n_b(v)` minus the product of the two
/// means: the covariance of the counts from trial to trial, about 0 for neurons that share the
/// stimulus only. `neurons` holds the trains of both, one per trial. One row per bin of the first
/// neuron. Fewer than two trials, and neurons with different numbers of them, are refused.
pub fn joint_psth(neurons: &[Vec<Vec<i32>>; 2], bin_size: usize) -> Result<Vec<Vec<f64>>, String> {
    let counts = counts_by_trial(neurons, bin_size)?;
    let trials = counts[0].len();
    if trials < 2 {
        return Err("joint_psth needs at least two trials per neuron".to_string());
    }
    let (a, b) = (residuals(&counts[0]), residuals(&counts[1]));
    let covariance = |u: usize, v: usize| {
        let products = a.iter().zip(&b).map(|(one, other)| one[u] * other[v]);
        products.sum::<f64>() / trials as f64
    };
    let bins = a[0].len();
    Ok((0..bins)
        .map(|u| (0..bins).map(|v| covariance(u, v)).collect())
        .collect())
}

/// Correlation index of two trains (Joris et al. 2006).
///
/// The number of pairs of spikes at most `delta_ms` apart, in whole steps, divided by the number that
/// two independent trains of the same rates have on average, `r_a * r_b * w * D` with the duration `D`
/// and the width `w` of the window: `2 k + 1` steps for one that reaches `k` steps to each side. 1 for
/// as many as by chance, without an upper limit; NaN when a train has no spike.
pub fn coincidence_index(
    train_a: &[i32],
    train_b: &[i32],
    dt: f64,
    delta_ms: f64,
) -> Result<f64, String> {
    let within = steps_within(delta_ms, dt * 1000.0)? as f64;
    let steps = train_a.len().max(train_b.len()) as f64;
    let [a, b] = [train_a, train_b].map(|train| spike_times(train, 1.0));
    if a.is_empty() || b.is_empty() {
        return Ok(f64::NAN);
    }
    let by_chance = a.len() as f64 * b.len() as f64 * (2.0 * within + 1.0) / steps;
    let pairs: usize = partners(&a, &b, within).sum();
    Ok(pairs as f64 / by_chance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn close(got: f64, wanted: f64) {
        assert!((got - wanted).abs() < 1e-12, "{got} is not {wanted}");
    }

    fn assert_matrix(got: &[Vec<f64>], wanted: &[&[f64]]) {
        assert_eq!(got.len(), wanted.len());
        for (row, values) in got.iter().zip(wanted) {
            assert_eq!(row.len(), values.len());
            row.iter().zip(*values).for_each(|(&a, &b)| close(a, b));
        }
    }

    /// A train with spikes at the given steps.
    fn train(spikes: &[usize], steps: usize) -> Vec<i32> {
        (0..steps)
            .map(|step| i32::from(spikes.contains(&step)))
            .collect()
    }

    /// A train with a spike in each step with the given probability.
    fn random(rng: &mut ChaCha8Rng, steps: usize, rate: f64) -> Vec<i32> {
        (0..steps)
            .map(|_| i32::from(rng.random::<f64>() < rate))
            .collect()
    }

    // ── steps_within ────────────────────────────────────────────────

    #[test]
    fn steps_within_counts_whole_steps() {
        for (duration, step, wanted) in
            [(0.3, 0.1, 3), (0.29, 0.1, 2), (0.0, 1.0, 0), (5.9, 1.0, 5)]
        {
            assert_eq!(steps_within(duration, step), Ok(wanted));
        }
        for (duration, step) in [
            (1.0, 0.0),
            (-1.0, 1.0),
            (1.0, f64::INFINITY),
            (f64::NAN, 1.0),
        ] {
            assert!(steps_within(duration, step).is_err());
        }
    }

    // ── cross_correlation ───────────────────────────────────────────

    /// The second train follows the first by two steps, so the peak lies at 2 ms.
    #[test]
    fn a_delay_is_a_positive_lag() {
        let (a, b) = (train(&[10, 30, 50], 100), train(&[12, 32, 52], 100));
        let (cc, lags) = cross_correlation(&a, &b, 5.0, 0.001).unwrap();
        let largest = cc.iter().copied().fold(f64::MIN, f64::max);
        assert_eq!(cc[7], largest);
        close(lags[7], 2.0);
        let (own, _) = cross_correlation(&a, &a, 5.0, 0.001).unwrap();
        close(own[5], 1.0);
        (0..5).for_each(|k| close(own[k], own[10 - k]));
    }

    /// 0.3 ms are three steps of 0.1 ms, and a lag beyond the trains has nothing in common.
    #[test]
    fn cross_correlation_takes_whole_steps_and_ends_with_the_trains() {
        let (cc, lags) = cross_correlation(&[1, 0], &[0, 1], 0.3, 0.0001).unwrap();
        assert_eq!(cc, [0.0, 0.0, 0.5, -1.0, 0.5, 0.0, 0.0]);
        close(lags[6], 0.3);
        for (a, b) in [(&[][..], &[1][..]), (&[0, 0], &[1, 0])] {
            assert_eq!(cross_correlation(a, b, 1.0, 0.001).unwrap().0, [0.0; 3]);
        }
    }

    #[test]
    fn a_lag_or_a_step_without_a_meaning_is_refused() {
        let message = |lag, dt| cross_correlation(&[1, 0], &[0, 1], lag, dt).unwrap_err();
        for dt in [0.0, -0.001, f64::NAN, f64::INFINITY] {
            assert!(message(1.0, dt).starts_with("dt must be finite and positive, got "));
        }
        for lag in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(message(lag, 0.001).starts_with("max_lag_ms must be finite and non-negative"));
        }
        type Measure = fn(&[i32], &[i32], f64, f64) -> Result<f64, String>;
        let measures: [Measure; 4] = [
            event_synchronization,
            spike_time_tiling_coefficient,
            coincidence_index,
            |a, _, dt, lag| autocorrelation_time(a, dt, lag),
        ];
        for measure in measures {
            for (dt, reach) in [(0.0, 1.0), (0.001, -1.0), (0.001, f64::NAN)] {
                let message = measure(&[1, 0], &[0, 1], dt, reach).unwrap_err();
                assert!(message.starts_with("cannot count steps of "));
            }
        }
    }

    // ── pairwise_correlation ────────────────────────────────────────

    /// The steps that all trains have are `[1, 0, 1, 0]`, its complement and `[1, 1, 0, 0]`.
    #[test]
    fn pairwise_correlation_by_hand() {
        let trains: [&[i32]; 3] = [&[1, 0, 1, 0, 1], &[0, 1, 0, 1], &[1, 1, 0, 0, 0, 1]];
        assert_matrix(
            &pairwise_correlation(&trains, 0.001),
            &[&[1.0, -1.0, 0.0], &[-1.0, 1.0, 0.0], &[0.0, 0.0, 1.0]],
        );
        assert_eq!(pairwise_correlation(&[], 0.001), [vec![0.0; 0]]);
    }

    #[test]
    fn a_train_that_does_not_vary_has_no_correlation() {
        let corr = pairwise_correlation(&[&[1, 0, 1], &[1, 1, 1]], 0.001);
        close(corr[0][0], 1.0);
        for value in [corr[0][1], corr[1][0], corr[1][1]] {
            assert!(value.is_nan());
        }
        assert!(pairwise_correlation(&[&[]], 0.001)[0][0].is_nan());
    }

    // ── event_synchronization ───────────────────────────────────────

    /// One pair of two and two spikes; a pair at the limit of 0.3 ms counts at steps of 0.1 ms.
    #[test]
    fn event_synchronization_counts_the_pairs() {
        let (a, b) = (train(&[10, 40], 100), train(&[13, 60], 100));
        close(event_synchronization(&a, &b, 0.0001, 0.3).unwrap(), 0.5);
        close(event_synchronization(&a, &b, 0.0001, 0.29).unwrap(), 0.0);
        close(event_synchronization(&a, &a, 0.001, 5.0).unwrap(), 1.0);
        close(event_synchronization(&a, &[0; 9], 0.001, 5.0).unwrap(), 0.0);
        // The spike at 10 belongs to two pairs.
        let near = train(&[9, 11], 100);
        let value = event_synchronization(&train(&[10], 100), &near, 0.001, 1.0).unwrap();
        close(value, 2.0_f64.sqrt());
    }

    // ── spike_train_coherence ───────────────────────────────────────

    /// A train and its complement have the coherence 1, and independent trains about 1 divided by
    /// the number of segments, 1/8 on average here.
    #[test]
    fn coherence_of_a_complement_and_of_independent_trains() {
        let mut rng = ChaCha8Rng::seed_from_u64(21);
        let (a, b) = (random(&mut rng, 9000, 0.2), random(&mut rng, 9000, 0.2));
        let complement: Vec<i32> = a.iter().map(|spike| 1 - spike).collect();
        let (same, freqs) = spike_train_coherence(&a, &complement, 0.001, None).unwrap();
        assert_eq!((same.len(), freqs.len()), (1001, 1001));
        assert!((freqs[1000] - 500.0).abs() < 1e-9);
        assert!(same.iter().all(|value| (value - 1.0).abs() < 1e-9));
        let (other, _) = spike_train_coherence(&a, &b, 0.001, None).unwrap();
        let mean = other.iter().sum::<f64>() / 1001.0;
        assert!((0.1..0.2).contains(&mean), "{mean}");
    }

    #[test]
    fn a_segment_has_to_fit_twice() {
        let coherence = |steps, segment| {
            spike_train_coherence(&vec![1; steps], &[0; 20], 0.001, segment).map(|(_, f)| f.len())
        };
        assert_eq!(coherence(8, None), Ok(0));
        assert_eq!(coherence(20, Some(13)), Ok(7));
        assert!(coherence(20, Some(14)).unwrap_err().contains("fit twice"));
    }

    // ── spike_time_tiling_coefficient ───────────────────────────────

    /// The shares and tiles are counted by hand in recordings of 100 steps.
    #[test]
    fn tiling_coefficient_by_hand() {
        let sttc = |a: &[usize], b: &[usize], delta_ms| {
            let (a, b) = (train(a, 100), train(b, 100));
            spike_time_tiling_coefficient(&a, &b, 0.001, delta_ms).unwrap()
        };
        close(sttc(&[10], &[12], 2.0), 1.0);
        close(sttc(&[10], &[13], 2.0), -0.04);
        // P_A = 1/2 with T_B = 6/100, and P_B = 1.
        close(sttc(&[10, 50], &[12], 3.0), (0.44 / 0.97 + 1.0) / 2.0);
        // The tiles of the first train are the steps 0 to 8 and 93 to 100.
        close(sttc(&[0, 3, 98], &[50], 5.0), -(0.1 + 0.15) / 2.0);
        // Tiles over the whole recording.
        close(sttc(&[10], &[90], 100.0), 1.0);
        close(sttc(&[], &[50], 5.0), 0.0);
    }

    // ── covariance_matrix, spike_count_covariance ───────────────────

    /// The counts are [2, 0, 1] and [0, 2, 1]; what is left after the last bin does not count.
    #[test]
    fn covariance_by_hand() {
        let trains: [&[i32]; 2] = [&[1, 1, 0, 0, 1, 0, 1], &[0, 0, 1, 1, 0, 1]];
        for measure in [covariance_matrix, spike_count_covariance] {
            let both = measure(&trains, 2).unwrap();
            assert_matrix(&both, &[&[1.0, -1.0], &[-1.0, 1.0]]);
            assert_matrix(&measure(&trains[..1], 2).unwrap(), &[&[1.0]]);
        }
    }

    #[test]
    fn a_covariance_needs_two_bins() {
        let short: [&[i32]; 2] = [&[1, 0, 1, 0], &[1, 0, 1]];
        for (trains, bin_size) in [(&short[..], 2), (&short[..1], 3), (&[], 0)] {
            let message = covariance_matrix(trains, bin_size).unwrap_err();
            assert_eq!(message, "a covariance needs trains with at least two bins");
        }
        let message = covariance_matrix(&short, 0).unwrap_err();
        assert_eq!(message, "bin_size must be a positive integer, got 0");
    }

    // ── autocorrelation_time ────────────────────────────────────────

    /// Four spikes and four silent steps have the autocorrelation 5/8, 2/8 and -1/8.
    #[test]
    fn autocorrelation_time_by_hand() {
        let burst = train(&[0, 1, 2, 3], 8);
        let time = |max_lag_ms| autocorrelation_time(&burst, 0.001, max_lag_ms).unwrap();
        close(time(100.0), 0.000_875);
        close(time(1.0), 0.000_625);
        close(time(0.0), 0.0);
        for constant in [&[][..], &[1; 100]] {
            close(autocorrelation_time(constant, 0.001, 50.0).unwrap(), 0.0);
        }
    }

    // ── noise_correlation, signal_correlation, joint_psth ───────────

    /// Two trials of two bins; the counts are [2, 0], [0, 2] and [1, 0], [1, 1].
    fn two_neurons() -> [Vec<Vec<i32>>; 2] {
        [
            vec![vec![1, 1, 0, 0], vec![0, 0, 1, 1]],
            vec![vec![1, 0, 0, 0], vec![0, 1, 1, 0]],
        ]
    }

    /// Residuals [1, -1, -1, 1] and [0, -1/2, 0, 1/2] have the correlation 1 / sqrt(2).
    #[test]
    fn noise_correlation_by_hand() {
        let r = 0.5_f64.sqrt();
        let corr = noise_correlation(&two_neurons(), 2).unwrap();
        assert_matrix(&corr, &[&[1.0, r], &[r, 1.0]]);
    }

    /// Mean responses [2, 1, 0] and [1, 1/2, 3/2] have the correlation -1/2.
    #[test]
    fn signal_correlation_by_hand() {
        let first = vec![vec![1, 1, 0, 1, 0, 0], vec![1, 1, 1, 0, 0, 0]];
        let second = vec![vec![1, 0, 0, 0, 1, 1], vec![0, 1, 1, 0, 0, 1]];
        let corr = signal_correlation(&[first, second], 2).unwrap();
        assert_matrix(&corr, &[&[1.0, -0.5], &[-0.5, 1.0]]);
    }

    /// The residuals of the first neuron are [1, -1], [-1, 1], those of the second [0, -1/2],
    /// [0, 1/2].
    #[test]
    fn joint_psth_by_hand() {
        let jpsth = joint_psth(&two_neurons(), 2).unwrap();
        assert_matrix(&jpsth, &[&[0.0, -0.5], &[0.0, 0.5]]);
    }

    /// Independent neurons have none, whatever their number: the mean over the neurons plays no part.
    /// The standard error is `1 / sqrt(4000)`.
    #[test]
    fn independent_neurons_share_no_noise() {
        let mut rng = ChaCha8Rng::seed_from_u64(23);
        let mut neuron = || -> Vec<_> { (0..100).map(|_| random(&mut rng, 2000, 0.2)).collect() };
        let corr = noise_correlation(&[neuron(), neuron()], 50).unwrap();
        assert!(corr[0][1].abs() < 0.07, "{}", corr[0][1]);
    }

    /// Counts that never vary give 0 beside the diagonal. The second mean response is 1/3 in every
    /// bin, which a float does not hold exactly.
    #[test]
    fn a_neuron_without_variability_correlates_with_nothing() {
        let alone: [&[f64]; 2] = [&[1.0, 0.0], &[0.0, 1.0]];
        let [first, second] = two_neurons();
        let same = vec![first[0].clone(), first[0].clone()];
        assert_matrix(&noise_correlation(&[same, second], 2).unwrap(), &alone);
        let third: Vec<Vec<i32>> = (0..3)
            .map(|trial| (0..10).map(|bin| i32::from(bin % 3 == trial)).collect())
            .collect();
        let varied = vec![vec![1, 0, 0, 1, 1, 0, 1, 0, 0, 0]; 3];
        assert_matrix(&signal_correlation(&[third, varied], 1).unwrap(), &alone);
    }

    #[test]
    fn neurons_need_the_same_trials() {
        let [first, second] = two_neurons();
        let one = |neuron: &Vec<Vec<i32>>| neuron[..1].to_vec();
        for neurons in [vec![first.clone(), one(&second)], vec![], vec![vec![]]] {
            for measure in [noise_correlation, signal_correlation] {
                let message = measure(&neurons, 2).unwrap_err();
                assert!(message.contains("same trials"));
            }
        }
        let single = [one(&first), one(&second)];
        for message in [
            noise_correlation(&single, 2).unwrap_err(),
            joint_psth(&single, 2).unwrap_err(),
        ] {
            assert!(message.contains("at least two trials"));
        }
        let message = noise_correlation(&[first, second], 0).unwrap_err();
        assert_eq!(message, "bin_size must be a positive integer, got 0");
    }

    // ── coincidence_index ───────────────────────────────────────────

    /// One pair where a window of five steps has 5/100 by chance.
    #[test]
    fn coincidence_index_by_hand() {
        let index = |a: &[usize], b: &[usize]| {
            coincidence_index(&train(a, 100), &train(b, 80), 0.001, 2.0).unwrap()
        };
        close(index(&[10], &[12]), 20.0);
        close(index(&[10], &[13]), 0.0);
        close(index(&[10, 90], &[9, 10, 11]), 3.0 / (2.0 * 3.0 * 0.05));
        assert!(index(&[], &[12]).is_nan());
        assert!(index(&[10], &[]).is_nan());
    }

    /// About 2000 pairs are expected, which gives a standard error of about 0.03.
    #[test]
    fn independent_trains_coincide_as_often_as_by_chance() {
        let mut rng = ChaCha8Rng::seed_from_u64(29);
        let (a, b) = (random(&mut rng, 40_000, 0.1), random(&mut rng, 40_000, 0.1));
        let index = coincidence_index(&a, &b, 0.001, 2.0).unwrap();
        assert!((index - 1.0).abs() < 0.12, "{index}");
    }
}
