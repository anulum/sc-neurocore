// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Surrogate spike train generation for significance testing

use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Gamma, Poisson};

use super::basic::spike_steps;
use super::correlation::steps_within;

/// Longest interval in the joint histogram and width of its smoothing (Louis et al. 2010).
const LONGEST_INTERVAL_MS: f64 = 100.0;
const SMOOTHING_MS: f64 = 3.0;

/// Put the intervals between the spikes into a random order.
///
/// The spike count, the first and the last spike and the distribution of the intervals stay; the
/// order of the intervals is lost. A train with fewer than three spikes comes back unchanged.
pub fn surrogate_isi_shuffle(binary_train: &[i32], seed: u64) -> Vec<i32> {
    let times = spike_steps(binary_train);
    if times.len() < 3 {
        return binary_train.to_vec();
    }
    let mut intervals: Vec<usize> = times.windows(2).map(|pair| pair[1] - pair[0]).collect();
    intervals.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));

    let mut out = vec![0; binary_train.len()];
    let mut step = times[0];
    out[step] = 1;
    for interval in intervals {
        step += interval;
        out[step] = 1;
    }
    out
}

/// Move every spike by a random time of its own.
///
/// The whole steps from `-dither_ms` to `dither_ms` are equally likely. A spike that would leave
/// the train stays at its end, and spikes that meet in one step become one. A duration that is no
/// usable length of time is refused.
pub fn surrogate_dither(
    binary_train: &[i32],
    dither_ms: f64,
    dt: f64,
    seed: u64,
) -> Result<Vec<i32>, String> {
    let reach = signed_steps(dither_ms, dt)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Ok(dithered(binary_train, reach, &mut rng))
}

/// The train with every spike moved by up to `reach` steps to either side.
pub(super) fn dithered(binary_train: &[i32], reach: i64, rng: &mut ChaCha8Rng) -> Vec<i32> {
    let mut out = vec![0; binary_train.len()];
    for step in spike_steps(binary_train) {
        let moved = (step as i64).saturating_add(rng.random_range(-reach..=reach));
        out[moved.clamp(0, binary_train.len() as i64 - 1) as usize] = 1;
    }
    out
}

/// Put the trials of a neuron into a random order.
///
/// Which trial of one neuron was recorded with which trial of another is lost. Returns the numbers
/// of the trials in their new order; the caller orders the trains.
pub fn surrogate_trial_shuffle(n_trials: usize, seed: u64) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..n_trials).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    indices.shuffle(&mut rng);
    indices
}

/// Poisson spike train with a constant rate.
///
/// Every step holds a spike with the probability `rate_hz * dt`, independently of the others
/// (Heeger 2000), which approaches a Poisson process when that probability is small. Returns 0 or 1
/// for each whole step. A duration that is no usable length of time is refused.
pub fn homogeneous_poisson(
    rate_hz: f64,
    duration_s: f64,
    dt: f64,
    seed: u64,
) -> Result<Vec<f64>, String> {
    let mut train = zeros(steps_within(duration_s, dt)?)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for value in &mut train {
        *value = f64::from(rng.random::<f64>() < rate_hz * dt);
    }
    Ok(train)
}

/// Poisson spike train with a rate that changes in time.
///
/// Spikes at the highest rate are kept with the probability of the rate at their time over the
/// highest rate (thinning, Lewis & Shedler 1979). `rate_func` gives the rate (Hz) at a time (s)
/// from the start. Returns 0 or 1 for each whole step, silent where the rate is not above zero. A
/// duration that is no usable length of time is refused.
pub fn inhomogeneous_poisson(
    rate_func: fn(f64) -> f64,
    duration_s: f64,
    dt: f64,
    seed: u64,
) -> Result<Vec<f64>, String> {
    let mut train = zeros(steps_within(duration_s, dt)?)?;
    let rates: Vec<f64> = (0..train.len()).map(|i| rate_func(i as f64 * dt)).collect();
    let highest = rates.iter().copied().fold(0.0, f64::max);
    if highest <= 0.0 {
        return Ok(train);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for (value, rate) in train.iter_mut().zip(rates) {
        let candidate = rng.random::<f64>() < highest * dt;
        let kept = rng.random::<f64>() < rate / highest;
        *value = f64::from(candidate && kept);
    }
    Ok(train)
}

/// Spike train whose intervals are drawn from a gamma distribution.
///
/// The intervals are independent with the mean `1 / rate_hz` and the coefficient of variation
/// `1 / sqrt(shape)` (Kuffler et al. 1957): a shape of 1 is a Poisson process, a larger one is more
/// regular and a smaller one burstier. Spikes that fall into one step become one. The train is
/// silent for a rate that is not above zero. A duration that is no usable length of time and a
/// shape that is not above zero are refused.
pub fn gamma_process(
    rate_hz: f64,
    shape: f64,
    duration_s: f64,
    dt: f64,
    seed: u64,
) -> Result<Vec<f64>, String> {
    let mut train = zeros(steps_within(duration_s, dt)?)?;
    if rate_hz <= 0.0 {
        return Ok(train);
    }
    let intervals = Gamma::new(shape, 1.0 / (rate_hz * shape)).map_err(|_| {
        format!(
            "rate_hz and shape must be finite and shape above zero, got {rate_hz:?} and {shape:?}"
        )
    })?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut time = rng.sample(intervals);
    while let Some(value) = train.get_mut((time / dt) as usize) {
        *value = 1.0;
        time += rng.sample(intervals);
    }
    Ok(train)
}

/// The bursts of a compound Poisson process as a train of single spikes.
///
/// Events arrive like the spikes of a Poisson process, and each brings a number of spikes drawn
/// from a Poisson distribution with the mean `burst_mean`, so an event can bring none. In the
/// process itself (Snyder & Miller 1991) the spikes of an event have the same time. A step of the
/// train holds one spike only, so they take one step after the other, starting at the event;
/// overlapping spikes become one, and a burst ends with the train. A duration that is no usable
/// length of time and a `burst_mean` that is negative or not finite are refused.
pub fn compound_poisson_process(
    rate_hz: f64,
    burst_mean: f64,
    duration_s: f64,
    dt: f64,
    seed: u64,
) -> Result<Vec<f64>, String> {
    let mut train = zeros(steps_within(duration_s, dt)?)?;
    if burst_mean == 0.0 {
        return Ok(train);
    }
    let sizes = Poisson::new(burst_mean)
        .map_err(|_| format!("burst_mean must be a finite number from zero, got {burst_mean:?}"))?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for start in 0..train.len() {
        if rng.random::<f64>() < rate_hz * dt {
            let size = rng.sample(sizes) as usize;
            let end = start.saturating_add(size).min(train.len());
            train[start..end].fill(1.0);
        }
    }
    Ok(train)
}

/// Move every spike within the joint distribution of the intervals before and after it.
///
/// A spike with the intervals `x` before and `y` after it moves by `t` with a probability
/// proportional to `J(x + t, y - t)` for `t` from `-dither_ms` to `dither_ms` (Louis, Gerstein,
/// Grün & Diesmann 2010, Front. Comput. Neurosci. 4:127). `J` is the square root of the histogram
/// of all pairs of neighbouring intervals up to 100 ms, one bin per time step, smoothed with a
/// Gaussian of 3 ms. The interval distribution is kept approximately and not exactly.
///
/// Every second spike moves first and the others follow with the new intervals, so that no two
/// spikes meet or change places. No interval gets shorter than the shortest one in the train. A
/// spike next to an interval above 100 ms has no place in the histogram and moves to every allowed
/// time with the same probability. The first and the last spike stay in place, so a train with
/// fewer than three spikes comes back unchanged. A duration that is no usable length of time is
/// refused.
pub fn surrogate_joint_isi(
    binary_train: &[i32],
    seed: u64,
    dither_ms: f64,
    dt: f64,
) -> Result<Vec<i32>, String> {
    let reach = signed_steps(dither_ms, dt)?;
    let mut times: Vec<i64> = spike_steps(binary_train)
        .iter()
        .map(|&t| t as i64)
        .collect();
    let intervals: Vec<i64> = times.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let Some(&shortest) = intervals.iter().min().filter(|_| intervals.len() > 1) else {
        return Ok(binary_train.to_vec());
    };
    let joint = JointIntervals::new(&intervals, shortest, dt)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // The spikes with odd numbers have only even ones as neighbours, so each half moves on its own.
    for first in [1, 2] {
        for spike in (first..times.len() - 1).step_by(2) {
            let before = times[spike] - times[spike - 1];
            let after = times[spike + 1] - times[spike];
            let earliest = (shortest - before).max(-reach);
            let latest = (after - shortest).min(reach);
            let mut cumulative = joint.cumulative_weights(before, after, earliest..=latest);
            let total = cumulative[cumulative.len() - 1];
            if before.max(after) > joint.longest || total == 0.0 {
                cumulative = (1..=cumulative.len()).map(|places| places as f64).collect();
            }
            let drawn = rng.random_range(0.0..cumulative[cumulative.len() - 1]);
            times[spike] += earliest + cumulative.partition_point(|&sum| sum <= drawn) as i64;
        }
    }
    let mut out = vec![0; binary_train.len()];
    for time in times {
        out[time as usize] = 1;
    }
    Ok(out)
}

/// The smoothed root of the histogram of neighbouring intervals, in steps.
struct JointIntervals {
    shortest: i64,
    longest: i64,
    /// Intervals before (rows) by intervals after a spike, from the shortest to the longest one.
    weights: Vec<f64>,
}

impl JointIntervals {
    fn new(intervals: &[i64], shortest: i64, dt: f64) -> Result<Self, String> {
        let longest = signed_steps(LONGEST_INTERVAL_MS, dt)?;
        // The smoothing must not lead below the shortest interval, into the refractory time.
        let side = (longest - shortest + 1).max(0) as usize;
        let mut weights = zeros(side.saturating_mul(side))?;
        for pair in intervals.windows(2) {
            if pair[0].max(pair[1]) <= longest {
                weights[(pair[0] - shortest) as usize * side + (pair[1] - shortest) as usize] +=
                    1.0;
            }
        }
        weights.iter_mut().for_each(|count| *count = count.sqrt());
        let sigma = SMOOTHING_MS / (dt * 1000.0);
        Ok(Self {
            shortest,
            longest,
            weights: smoothed(&smoothed(&weights, side, sigma), side, sigma),
        })
    }

    /// The running sum of the weights of the moves of a spike between two intervals.
    fn cumulative_weights(
        &self,
        before: i64,
        after: i64,
        moves: std::ops::RangeInclusive<i64>,
    ) -> Vec<f64> {
        let side = self.longest - self.shortest + 1;
        let mut sum = 0.0;
        moves
            .map(|t| {
                if (before + t).max(after - t) <= self.longest {
                    let row = before + t - self.shortest;
                    sum += self.weights[(row * side + after - t - self.shortest) as usize];
                }
                sum
            })
            .collect()
    }
}

/// Smooth the rows of a square matrix with a Gaussian and exchange rows and columns.
///
/// The Gaussian ends at four standard deviations and the values are mirrored at the edges, as in
/// `scipy.ndimage.gaussian_filter`.
fn smoothed(matrix: &[f64], side: usize, sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5) as i64;
    let gaussian = |x: i64| (-0.5 * (x as f64 / sigma).powi(2)).exp();
    let kernel: Vec<f64> = (-radius..=radius).map(gaussian).collect();
    let total: f64 = kernel.iter().sum();
    let size = side as i64;
    let mut out = vec![0.0; matrix.len()];
    for row in 0..side {
        let mirrored = |i: i64| {
            let place = i.rem_euclid(2 * size);
            matrix[row * side + place.min(2 * size - 1 - place) as usize]
        };
        let padded: Vec<f64> = (-radius..size + radius).map(mirrored).collect();
        for (column, values) in padded.windows(kernel.len()).enumerate() {
            let sum: f64 = values.iter().zip(&kernel).map(|(v, w)| v * w).sum();
            out[column * side + row] = sum / total;
        }
    }
    out
}

/// Put the steps inside every bin into a random order (Hatsopoulos et al. 2003).
///
/// The spike count of each bin stays; the times inside the bins are lost. The last bin can be
/// shorter. A bin without a step is refused.
pub fn surrogate_bin_shuffling(
    binary_train: &[i32],
    bin_size: usize,
    seed: u64,
) -> Result<Vec<i32>, String> {
    if bin_size == 0 {
        return Err("bin_size must be at least 1, got 0".to_string());
    }
    let mut out = binary_train.to_vec();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for bin in out.chunks_mut(bin_size) {
        bin.shuffle(&mut rng);
    }
    Ok(out)
}

/// Shift the whole train by one random time, round the end (Hatsopoulos et al. 2003).
///
/// Every shift of up to `max_shift` steps to either side is equally likely. All intervals stay
/// except the one across the end; the times relative to other trains are lost. A negative
/// `max_shift` is refused.
pub fn surrogate_spike_train_shifting(
    binary_train: &[i32],
    max_shift: i64,
    seed: u64,
) -> Result<Vec<i32>, String> {
    if max_shift < 0 {
        return Err(format!("max_shift must be at least 0, got {max_shift}"));
    }
    let mut out = binary_train.to_vec();
    if !out.is_empty() {
        let shift = ChaCha8Rng::seed_from_u64(seed).random_range(-max_shift..=max_shift);
        let steps = shift.rem_euclid(out.len() as i64);
        out.rotate_right(steps as usize);
    }
    Ok(out)
}

/// The whole steps in a duration, as a number that can be negative after a subtraction.
fn signed_steps(duration_ms: f64, dt: f64) -> Result<i64, String> {
    i64::try_from(steps_within(duration_ms, dt * 1000.0)?)
        .map_err(|_| format!("too many steps of {dt:?} s in {duration_ms:?} ms"))
}

/// Zeros, or a message if so many do not fit into memory.
fn zeros(size: usize) -> Result<Vec<f64>, String> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(size)
        .map_err(|_| format!("{size} values do not fit into memory"))?;
    values.resize(size, 0.0);
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A train that starts and ends with a spike and has these intervals in steps.
    fn train_of(intervals: &[usize]) -> Vec<i32> {
        let mut train = vec![1];
        for &interval in intervals {
            train.resize(train.len() + interval - 1, 0);
            train.push(1);
        }
        train
    }

    fn intervals_of(train: &[i32]) -> Vec<usize> {
        let times = spike_steps(train);
        times.windows(2).map(|pair| pair[1] - pair[0]).collect()
    }

    fn spikes(train: &[f64]) -> f64 {
        assert!(train.iter().all(|&value| value == 0.0 || value == 1.0));
        train.iter().sum()
    }

    /// The number of times each move from `-reach` to `reach` was drawn.
    fn counts_of(moves: impl Iterator<Item = i64>, reach: i64) -> Vec<f64> {
        let mut counts = vec![0.0; 2 * reach as usize + 1];
        for shift in moves {
            counts[(shift + reach) as usize] += 1.0;
        }
        counts
    }

    #[test]
    fn shuffled_intervals_are_the_same_in_another_order() {
        let intervals: Vec<usize> = (1..=30).collect();
        let train = train_of(&intervals);
        let surrogate = surrogate_isi_shuffle(&train, 42);
        assert_eq!(surrogate.len(), train.len());
        let mut shuffled = intervals_of(&surrogate);
        assert_ne!(shuffled, intervals);
        shuffled.sort();
        assert_eq!(shuffled, intervals);
        assert_eq!((surrogate[0], surrogate[train.len() - 1]), (1, 1));
        assert_eq!(surrogate, surrogate_isi_shuffle(&train, 42));
        assert_eq!(surrogate_isi_shuffle(&[0, 1, 0, 1, 0], 0), [0, 1, 0, 1, 0]);
    }

    #[test]
    fn every_move_of_a_dithered_spike_is_equally_likely() {
        // 2200 spikes far apart move by -5 to 5 steps: 200 each, with five standard deviations.
        let mut train = vec![0; 220_000];
        train
            .iter_mut()
            .skip(50)
            .step_by(100)
            .for_each(|value| *value = 1);
        let surrogate = surrogate_dither(&train, 5.0, 0.001, 7).unwrap();
        let moves = spike_steps(&surrogate)
            .into_iter()
            .map(|time| time as i64 % 100 - 50);
        let counts = counts_of(moves, 5);
        assert!(counts
            .iter()
            .all(|count| (count - 200.0).abs() <= 5.0 * 200.0_f64.sqrt()));
        assert_eq!(counts.iter().sum::<f64>(), 2200.0);
        // Below one step nothing moves; three steps of 0.1 ms fit into 0.3 ms.
        assert_eq!(surrogate_dither(&train, 0.9, 0.001, 7), Ok(train));
        assert_eq!(signed_steps(0.3, 0.0001), Ok(3));
    }

    #[test]
    fn a_dithered_spike_stays_in_the_train() {
        for seed in 0..50 {
            let surrogate = surrogate_dither(&[1, 0, 0], 1e15, 0.001, seed).unwrap();
            assert!(surrogate == [1, 0, 0] || surrogate == [0, 0, 1]);
        }
        assert_eq!(surrogate_dither(&[], 5.0, 0.001, 0), Ok(vec![]));
    }

    #[test]
    fn trials_are_put_into_another_order() {
        let mut order = surrogate_trial_shuffle(20, 42);
        assert!(!order.is_sorted());
        order.sort();
        assert_eq!(order, (0..20).collect::<Vec<_>>());
    }

    #[test]
    fn a_poisson_train_has_its_rate() {
        // 100000 steps with p = 0.05, and five standard deviations of a binomial count.
        let train = homogeneous_poisson(50.0, 100.0, 0.001, 42).unwrap();
        assert_eq!(train.len(), 100_000);
        assert!((spikes(&train) - 5000.0).abs() <= 5.0 * (5000.0 * 0.95_f64).sqrt());
        assert_eq!(homogeneous_poisson(50.0, 0.3, 0.1, 0).unwrap().len(), 3);
        assert_eq!(homogeneous_poisson(0.0, 0.3, 0.1, 0), Ok(vec![0.0; 3]));
    }

    #[test]
    fn a_changing_rate_is_followed() {
        // The rate is 80 Hz, then 20 Hz and then 0, for 50000 steps each.
        fn rate(time: f64) -> f64 {
            [80.0, 20.0, 0.0][(time / 50.0) as usize]
        }
        let train = inhomogeneous_poisson(rate, 150.0, 0.001, 42).unwrap();
        assert_eq!(train.len(), 150_000);
        assert!((spikes(&train[..50_000]) - 4000.0).abs() <= 5.0 * 4000.0_f64.sqrt());
        assert!((spikes(&train[50_000..100_000]) - 1000.0).abs() <= 5.0 * 1000.0_f64.sqrt());
        assert_eq!(spikes(&train[100_001..]), 0.0);
        assert_eq!(
            inhomogeneous_poisson(|_| -1.0, 0.3, 0.1, 0),
            Ok(vec![0.0; 3])
        );
    }

    #[test]
    fn gamma_intervals_have_their_mean_and_spread() {
        // Shape 4 at 10 Hz: intervals of 1000 steps with a coefficient of variation of 1 / 2.
        let train = gamma_process(10.0, 4.0, 1000.0, 0.0001, 42).unwrap();
        let steps: Vec<i32> = train.iter().map(|&value| value as i32).collect();
        let intervals: Vec<f64> = intervals_of(&steps).iter().map(|&i| i as f64).collect();
        let n = intervals.len() as f64;
        let mean = intervals.iter().sum::<f64>() / n;
        let variance = intervals.iter().map(|i| (i - mean).powi(2)).sum::<f64>() / n;
        // Five standard deviations of a mean of 10000 intervals; the spread is known to 1 % or so.
        assert!(
            (mean / 1000.0 - 1.0).abs() <= 5.0 * 0.5 / n.sqrt(),
            "{mean}"
        );
        assert!((variance.sqrt() / mean - 0.5).abs() <= 0.025, "{variance}");
        assert_eq!(gamma_process(0.0, 1.0, 0.3, 0.1, 0), Ok(vec![0.0; 3]));
    }

    #[test]
    fn bursts_have_their_mean_size() {
        // A step is silent when no event before it reaches it: exp(-rate * dt * burst_mean).
        let train = compound_poisson_process(1.0, 5.0, 1000.0, 0.001, 42).unwrap();
        let wanted = -1e6 * (-0.005_f64).exp_m1();
        // Five standard deviations of the sum of 1000 Poisson counts with random number.
        assert!((spikes(&train) - wanted).abs() <= 5.0 * (1000.0 * 30.0_f64).sqrt());
        assert_eq!(
            compound_poisson_process(1.0, 0.0, 0.3, 0.1, 0),
            Ok(vec![0.0; 3])
        );
        // An event in every step with a burst that the end of the train cuts.
        assert_eq!(
            compound_poisson_process(10.0, 1e6, 0.3, 0.1, 0),
            Ok(vec![1.0; 3])
        );
    }

    #[test]
    fn useless_input_is_refused() {
        let train = [1, 0, 1, 0, 0, 1];
        for (duration, dt) in [
            (-1.0, 0.001),
            (1.0, 0.0),
            (f64::NAN, 0.001),
            (1.0, f64::NAN),
        ] {
            assert!(surrogate_dither(&train, duration, dt, 0).is_err());
            assert!(surrogate_joint_isi(&train, 0, duration, dt).is_err());
            assert!(homogeneous_poisson(50.0, duration, dt, 0).is_err());
            assert!(inhomogeneous_poisson(|_| 50.0, duration, dt, 0).is_err());
            assert!(gamma_process(50.0, 2.0, duration, dt, 0).is_err());
            assert!(compound_poisson_process(50.0, 2.0, duration, dt, 0).is_err());
        }
        for shape in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(gamma_process(50.0, shape, 1.0, 0.001, 0).is_err());
        }
        for burst_mean in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(compound_poisson_process(50.0, burst_mean, 1.0, 0.001, 0).is_err());
        }
        assert!(surrogate_dither(&train, 1e300, 0.001, 0).is_err());
        assert!(homogeneous_poisson(50.0, 1e300, 0.001, 0).is_err());
        assert!(surrogate_bin_shuffling(&train, 0, 0).is_err());
        assert!(surrogate_spike_train_shifting(&train, -1, 0).is_err());
    }

    #[test]
    fn a_smoothed_impulse_is_the_gaussian_and_its_mirror_image() {
        let (side, sigma) = (20, 1.5);
        let mut matrix = vec![0.0; side * side];
        matrix[9 * side + 2] = 1.0;
        let out = smoothed(&smoothed(&matrix, side, sigma), side, sigma);
        let gaussian = |x: f64| (-0.5 * (x / sigma).powi(2)).exp() * f64::from(x.abs() <= 6.0);
        let total: f64 = (-6..=6).map(|x| gaussian(f64::from(x))).sum();
        for row in 0..side {
            for column in 0..side {
                let along = gaussian(row as f64 - 9.0) / total;
                // The value left of the first column is the first column, so 2 is mirrored at -3.
                let across = gaussian(column as f64 - 2.0) + gaussian(column as f64 + 3.0);
                let wanted = along * across / total;
                assert!((out[row * side + column] - wanted).abs() < 1e-15);
            }
        }
        // A matrix below the width of the Gaussian is mirrored again and again.
        let even = smoothed(&[2.0; 9], 3, 5.0);
        assert!(even.iter().all(|value| (value - 2.0).abs() < 1e-14));
    }

    #[test]
    fn a_joint_surrogate_keeps_the_spikes_near_their_places() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let intervals: Vec<usize> = (0..300).map(|_| rng.random_range(4..160)).collect();
        let train = train_of(&intervals);
        for (dither_ms, dt, reach) in [(10.0, 0.001, 10), (3.0, 0.0005, 6), (0.0, 0.001, 0)] {
            let mut moves = vec![];
            for seed in 0..5 {
                let surrogate = surrogate_joint_isi(&train, seed, dither_ms, dt).unwrap();
                assert!(intervals_of(&surrogate).iter().min() >= intervals.iter().min());
                let pairs = spike_steps(&surrogate).into_iter().zip(spike_steps(&train));
                let moved: Vec<i64> = pairs.map(|(new, old)| new as i64 - old as i64).collect();
                assert_eq!((moved.len(), moved[0], moved[300]), (301, 0, 0));
                moves.extend(moved);
            }
            assert_eq!(moves.iter().min(), Some(&-reach));
            assert_eq!(moves.iter().max(), Some(&reach));
        }
        let few = train_of(&[7]);
        assert_eq!(surrogate_joint_isi(&few, 0, 10.0, 0.001), Ok(few));
    }

    #[test]
    fn a_spike_moves_as_the_smoothed_histogram_says() {
        // Steps of 2 ms: with one pair (10, 30) in reach the Gaussian of 1.5 steps gives p(t) as
        // exp(-t^2 / 1.5^2).
        let train = train_of(&[10, 30, 100, 3]);
        let draw = |seed| surrogate_joint_isi(&train, seed, 10.0, 0.002).unwrap();
        let moves = (0..1000).map(|seed| spike_steps(&draw(seed))[1] as i64 - 10);
        let share: Vec<f64> = (-5..=5).map(|t| (-f64::from(t * t) / 2.25).exp()).collect();
        let total: f64 = share.iter().sum();
        for (count, share) in counts_of(moves, 5).iter().zip(&share) {
            let wanted = 1000.0 * share / total;
            // Five standard deviations of a count, and one spike for the empty tails.
            assert!((count - wanted).abs() <= 5.0 * wanted.sqrt() + 1.0);
        }
    }

    #[test]
    fn the_histogram_enters_with_its_square_root() {
        // Four pairs (20, 60) and one (60, 20): a spike lands at the rarer place with p = 1 / 3.
        let gap = [200, 5, 200, 200, 200, 200];
        let mut intervals = [&[20, 60][..], &gap].concat().repeat(4);
        intervals.extend([60, 20]);
        intervals.extend(gap);
        let train = train_of(&intervals);
        let starts: Vec<usize> = spike_steps(&train).into_iter().step_by(8).collect();
        let mut late = 0.0;
        for seed in 0..300 {
            let surrogate = surrogate_joint_isi(&train, seed, 50.0, 0.001).unwrap();
            let times = spike_steps(&surrogate);
            // The spike before a gap of 200 does not move much beside a pair of 80 steps.
            for (k, start) in starts.iter().enumerate().take(5) {
                late += f64::from(times[8 * k + 1] - start > 40);
            }
        }
        // Four standard deviations of a share of 1500 draws; without the root it would be 1 / 5.
        assert!((late / 1500.0 - 1.0 / 3.0).abs() <= 4.0 * (2.0_f64 / 9.0 / 1500.0).sqrt());
    }

    #[test]
    fn a_spike_between_long_intervals_moves_anywhere() {
        // Outside the histogram of 100 ms each of the 21 moves has the same probability.
        let train = train_of(&[150, 150, 85]);
        let draw = |seed| surrogate_joint_isi(&train, seed, 10.0, 0.001).unwrap();
        let moves = (0..1050).map(|seed| spike_steps(&draw(seed))[1] as i64 - 150);
        let counts = counts_of(moves, 10);
        // Five standard deviations of a count of 50.
        assert!(counts.iter().all(|count| (count - 50.0).abs() <= 35.0));
        // Steps of 0.2 s are longer than the histogram.
        let slow = surrogate_joint_isi(&train, 1, 2000.0, 0.2).unwrap();
        assert_eq!(slow.iter().sum::<i32>(), 4);
    }

    #[test]
    fn shuffled_bins_keep_their_counts() {
        let train: Vec<i32> = (0..95).map(|i| i32::from(i % 10 < 3 || i > 60)).collect();
        let surrogate = surrogate_bin_shuffling(&train, 10, 42).unwrap();
        assert_ne!(surrogate, train);
        let counts = |t: &[i32]| -> Vec<i32> { t.chunks(10).map(|bin| bin.iter().sum()).collect() };
        assert_eq!(counts(&surrogate), counts(&train));
        assert_eq!(surrogate_bin_shuffling(&train, 1, 42), Ok(train));
    }

    #[test]
    fn a_shifted_train_goes_round_the_end() {
        let train = [1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut shifts = vec![];
        for seed in 0..200 {
            let shifted = surrogate_spike_train_shifting(&train, 3, seed).unwrap();
            let shift = (-3..=3).find(|&shift| {
                (0..12_i64)
                    .all(|i| shifted[(i + shift).rem_euclid(12) as usize] == train[i as usize])
            });
            shifts.push(shift.unwrap());
        }
        let counts = counts_of(shifts.into_iter(), 3);
        // Four standard deviations of a count of 200 / 7.
        assert!(counts
            .iter()
            .all(|count| (count - 200.0 / 7.0).abs() <= 22.0));
        assert_eq!(
            surrogate_spike_train_shifting(&train, 0, 1),
            Ok(train.to_vec())
        );
        assert_eq!(surrogate_spike_train_shifting(&[], 10, 0), Ok(vec![]));
    }
}
