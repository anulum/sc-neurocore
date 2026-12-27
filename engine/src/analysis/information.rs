// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Information-theoretic measures for spike trains

use std::collections::BTreeMap;

use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

use super::basic::bin_spike_train;

/// Shannon entropy in bits of a distribution in which each value is as likely as it is frequent.
fn entropy<T: Ord>(values: impl IntoIterator<Item = T>) -> f64 {
    let mut counts = BTreeMap::new();
    for value in values {
        *counts.entry(value).or_insert(0_usize) += 1;
    }
    let total = counts.values().sum::<usize>() as f64;
    let shares = counts.values().map(|&count| count as f64 / total);
    shares.map(|share| share * (1.0 / share).log2()).sum()
}

/// Mutual information in bits of the spike counts of two trains, `H(A) + H(B) - H(A, B)`.
///
/// The bins that only the longer train has are not used. NaN for bins without steps.
pub fn mutual_information(train_a: &[i32], train_b: &[i32], bin_size: usize) -> f64 {
    if bin_size == 0 {
        return f64::NAN;
    }
    let (a, b) = (
        bin_spike_train(train_a, bin_size),
        bin_spike_train(train_b, bin_size),
    );
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    (entropy(a) + entropy(b) - entropy(a.iter().zip(b))).max(0.0)
}

/// Transfer entropy in bits from the source to the target (Schreiber 2000,
/// doi:10.1103/PhysRevLett.85.461) with one bin of the past of each.
///
/// It is `H(T | T') - H(T | T', S')` for the spike count `T` of the target in a bin and the counts
/// `T'` of the target and `S'` of the source `lag` bins before. 0 for trains of `lag` bins or fewer,
/// NaN for bins without steps.
pub fn transfer_entropy(source: &[i32], target: &[i32], bin_size: usize, lag: usize) -> f64 {
    if bin_size == 0 {
        return f64::NAN;
    }
    let source = bin_spike_train(source, bin_size);
    let target = bin_spike_train(target, bin_size);
    let n = source.len().min(target.len());
    if n <= lag {
        return 0.0;
    }
    let (future, past, driver) = (&target[lag..n], &target[..n - lag], &source[..n - lag]);
    let own = entropy(future.iter().zip(past)) - entropy(past);
    let both = past.iter().zip(driver);
    let driven = entropy(future.iter().zip(both.clone())) - entropy(both);
    (own - driven).max(0.0)
}

/// Whether there is a spike in each bin.
fn spiking_bins(binary_train: &[i32], bin_size: usize) -> Vec<bool> {
    let counts = bin_spike_train(binary_train, bin_size);
    counts.into_iter().map(|count| count > 0).collect()
}

/// Entropy in bits of the binary words of a train (Strong et al. 1998,
/// doi:10.1103/PhysRevLett.80.197, equation 1).
///
/// A bin with a spike is a 1 and a bin without one a 0; a word of `word_length` neighbouring bins
/// begins at each bin. A short train holds few of the possible words, so its entropy comes out too
/// low. NaN for a train shorter than a word, and for bins or words without a length.
pub fn spike_train_entropy(binary_train: &[i32], bin_size: usize, word_length: usize) -> f64 {
    if bin_size == 0 || word_length == 0 {
        return f64::NAN;
    }
    let bins = spiking_bins(binary_train, bin_size);
    if bins.len() < word_length {
        return f64::NAN;
    }
    entropy(bins.windows(word_length))
}

/// Entropy in bits that the words keep when the stimulus is the same (de Ruyter van Steveninck et
/// al. 1997, doi:10.1126/science.275.5307.1805; Strong et al. 1998, equation 9).
///
/// The train holds `n_trials` repeats of one stimulus, one after the other and equally long. The
/// words that the repeats have at the same time after their start give one entropy, and the result is
/// the mean over these times. It is at most `log2(n_trials)`. NaN when a repeat is shorter than a
/// word, for fewer than two repeats, and for bins or words without a length.
pub fn noise_entropy(
    binary_train: &[i32],
    n_trials: usize,
    bin_size: usize,
    word_length: usize,
) -> f64 {
    if n_trials < 2 || bin_size == 0 || word_length == 0 {
        return f64::NAN;
    }
    let steps = binary_train.len() / n_trials;
    if steps / bin_size < word_length {
        return f64::NAN;
    }
    let repeats: Vec<Vec<bool>> = binary_train
        .chunks_exact(steps)
        .take(n_trials)
        .map(|repeat| spiking_bins(repeat, bin_size))
        .collect();
    let times = steps / bin_size - word_length + 1;
    let at = |t: usize| entropy(repeats.iter().map(|bins| &bins[t..t + word_length]));
    (0..times).map(at).sum::<f64>() / times as f64
}

/// Stimulus-specific information in bits (Butts 2003, doi:10.1088/0954-898X_14_2_301), one value
/// per stimulus in the order of their numbers.
///
/// A response `r` narrows the choice of the stimulus by `H(S) - H(S|r)`, and the value of a stimulus
/// is the mean of this over its trials. Weighted with the shares of the stimuli the values add up to
/// the mutual information of stimulus and response. Equal numbers are the same response. The trials
/// that only the longer slice has are not used.
pub fn stimulus_specific_information(spike_counts: &[f64], stimulus_ids: &[i64]) -> Vec<f64> {
    let n = spike_counts.len().min(stimulus_ids.len());
    let mut stimuli_of_response: BTreeMap<u64, Vec<i64>> = BTreeMap::new();
    for (response, &stimulus) in spike_counts.iter().zip(stimulus_ids) {
        // Adding zero turns -0.0 into 0.0.
        let key = (response + 0.0).to_bits();
        stimuli_of_response.entry(key).or_default().push(stimulus);
    }
    let before = entropy(&stimulus_ids[..n]);
    let mut told: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
    for stimuli in stimuli_of_response.values() {
        let bits = before - entropy(stimuli);
        for &stimulus in stimuli {
            told.entry(stimulus).or_default().push(bits);
        }
    }
    let mean = |bits: &Vec<f64>| bits.iter().sum::<f64>() / bits.len() as f64;
    told.values().map(mean).collect()
}

/// The values from zero on with noise of 1e-10 of their range, so that no two are equal.
fn without_ties(values: &[f64], rng: &mut ChaCha8Rng) -> Vec<f64> {
    let first = values.iter().copied().fold(f64::INFINITY, f64::min);
    let last = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let spread = if last > first { last - first } else { 1.0 };
    values
        .iter()
        .map(|value| value - first + 1e-10 * spread * rng.sample::<f64, _>(StandardNormal))
        .collect()
}

/// First estimator of the mutual information of Kraskov et al. (2004,
/// doi:10.1103/PhysRevE.69.066138, equation 8), in nats.
///
/// `I = psi(k) + psi(N) - < psi(n_x + 1) + psi(n_y + 1) >`, where `n_x` counts the points whose `x`
/// is closer than the `k`-th neighbour of a point in the larger of the two distances and `n_y` those
/// whose `y` is. The digamma function `psi` of a whole number is a harmonic number minus a constant,
/// and the constant cancels.
///
/// The estimator needs values without repeats, so noise of 1e-10 of the range, always the same, is
/// added. An estimate below zero is returned as zero. The samples that only the longer slice has are
/// not used. NaN for `k` samples or fewer, a sample that is not finite and a `k` of 0.
pub fn kozachenko_leonenko_mi(x: &[f64], y: &[f64], k: usize) -> f64 {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    if k == 0 || n <= k || !x.iter().chain(y).all(|v| v.is_finite()) {
        return f64::NAN;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let (x, y) = (without_ties(x, &mut rng), without_ties(y, &mut rng));
    let mut harmonic = vec![0.0_f64];
    for i in 1..n {
        harmonic.push(harmonic[i - 1] + 1.0 / i as f64);
    }
    let mut total = 0.0;
    for (xi, yi) in x.iter().zip(&y) {
        let dx: Vec<f64> = x.iter().map(|v| (v - xi).abs()).collect();
        let dy: Vec<f64> = y.iter().map(|v| (v - yi).abs()).collect();
        let mut distances: Vec<f64> = dx.iter().zip(&dy).map(|(a, b)| a.max(*b)).collect();
        // The point itself comes first at distance 0, and it is not one of the points counted.
        let radius = *distances.select_nth_unstable_by(k, f64::total_cmp).1;
        let closer = |d: &[f64]| d.iter().filter(|&&v| v < radius).count().saturating_sub(1);
        total += harmonic[closer(&dx)] + harmonic[closer(&dy)];
    }
    (harmonic[k - 1] + harmonic[n - 1] - total / n as f64).max(0.0)
}

/// Test whether a rate explains the times of the spikes (Brown et al. 2002,
/// doi:10.1162/08997660252741149, equations 2.16 and 2.17).
///
/// With the right rate the integrals of the rate between neighbouring spikes, `tau_k`, are
/// exponential with mean 1, and `z_k = 1 - exp(-tau_k)` is uniform on 0 to 1. The first value is the
/// Kolmogorov-Smirnov statistic of the ordered `z_k`, `max_k max(k/n - z_k, z_k - (k - 1)/n)`; the
/// second says whether it is below `1.36 / sqrt(n)`, which a right rate exceeds in 5 % of the cases.
///
/// `rate_func` gives the rate in Hz at a time in seconds. Its integral is taken with 20 points
/// between two spikes. The statistic is NaN and the test not passed with fewer than five spikes from
/// `t_start` to `t_end` and with a rate that is not a number.
pub fn time_rescaling_ks_test(
    times: &[f64],
    rate_func: impl Fn(f64) -> f64,
    t_start: f64,
    t_end: f64,
) -> (f64, bool) {
    const POINTS: usize = 20;
    let recorded = |t: &f64| (t_start..=t_end).contains(t);
    let mut spikes: Vec<f64> = times.iter().copied().filter(recorded).collect();
    spikes.sort_by(f64::total_cmp);
    let n = spikes.len();
    if n < 5 {
        return (f64::NAN, false);
    }
    let mut z = Vec::with_capacity(n);
    let mut before = t_start;
    for &spike in &spikes {
        let step = (spike - before) / (POINTS - 1) as f64;
        let rates: Vec<f64> = (0..POINTS)
            .map(|i| rate_func(before + i as f64 * step))
            .collect();
        let integral = rates.windows(2).map(|r| 0.5 * (r[0] + r[1]) * step);
        z.push(-(-integral.sum::<f64>()).exp_m1());
        before = spike;
    }
    if z.iter().any(|v| v.is_nan()) {
        return (f64::NAN, false);
    }
    z.sort_by(f64::total_cmp);
    let distance = |(i, v): (usize, &f64)| {
        let (below, above) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
        (above - v).max(v - below)
    };
    let statistic = z.iter().enumerate().map(distance).fold(0.0, f64::max);
    (statistic, statistic < 1.36 / (n as f64).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entropy of a choice with the chances 1/4 and 3/4.
    const QUARTER: f64 = 0.811_278_124_459_132_8;

    fn assert_near(value: f64, wanted: f64) {
        assert!((value - wanted).abs() < 1e-12, "{value} is not {wanted}");
    }

    #[test]
    fn entropy_of_shares_by_hand() {
        assert_near(entropy([5, 5, 5]), 0.0);
        assert_near(entropy(["a", "b", "c", "d"]), 2.0);
        assert_near(entropy([1, 1, 1, 0]), QUARTER);
        assert_near(entropy::<i32>([]), 0.0);
    }

    // ── mutual_information ──────────────────────────────────────────

    #[test]
    fn mutual_information_of_equal_and_of_independent_counts() {
        let (a, b) = ([0, 0, 1, 1], [0, 1, 0, 1]);
        assert_near(mutual_information(&a, &a, 1), 1.0);
        assert_near(mutual_information(&a, &b, 1), 0.0);
        assert_near(mutual_information(&a, &[1, 1, 0, 0, 1, 0], 1), 1.0);
        // Counts of 0 and 2 against 1 and 1.
        assert_near(mutual_information(&a, &b, 2), 0.0);
    }

    #[test]
    fn mutual_information_of_useless_input() {
        assert_near(mutual_information(&[], &[1, 0], 1), 0.0);
        assert_near(mutual_information(&[1, 0], &[1, 0], 9), 0.0);
        assert!(mutual_information(&[1, 0], &[1, 0], 0).is_nan());
    }

    // ── transfer_entropy ────────────────────────────────────────────

    /// The target repeats the source one step later. Its future and past are 00, 00, 10 and 11 with
    /// 1.5 bits together and `QUARTER` for the past; the source leaves nothing open.
    #[test]
    fn transfer_entropy_of_a_copy_by_hand() {
        let (source, target) = ([0, 0, 1, 1, 0], [0, 0, 0, 1, 1]);
        assert_near(transfer_entropy(&source, &target, 1, 1), 1.5 - QUARTER);
        assert_near(transfer_entropy(&target, &target, 1, 1), 0.0);
        assert_near(transfer_entropy(&[1; 5], &target, 1, 1), 0.0);
    }

    #[test]
    fn transfer_entropy_of_useless_input() {
        assert_eq!(transfer_entropy(&[1, 0], &[0, 1], 1, 2), 0.0);
        assert_near(transfer_entropy(&[1, 0], &[0, 1], 1, 0), 0.0);
        assert!(transfer_entropy(&[1, 0], &[0, 1], 0, 1).is_nan());
    }

    // ── spike_train_entropy ─────────────────────────────────────────

    /// The words 10, 01, 10, 01; and the bins 1, 0, 1 with two steps each.
    #[test]
    fn entropy_of_words_by_hand() {
        assert_near(spike_train_entropy(&[1, 0, 1, 0, 1], 1, 2), 1.0);
        let thirds = 3.0_f64.log2() - 2.0 / 3.0;
        assert_near(spike_train_entropy(&[1, 0, 0, 0, 1, 1], 2, 1), thirds);
        assert_near(spike_train_entropy(&[1; 100], 10, 4), 0.0);
    }

    /// Two words that differ only in their first of 70 bins.
    #[test]
    fn long_words_are_told_apart_by_every_bin() {
        let mut train = vec![0; 71];
        train[0] = 1;
        assert_near(spike_train_entropy(&train, 1, 70), 1.0);
    }

    #[test]
    fn words_need_a_length_and_a_train() {
        assert!(spike_train_entropy(&[1, 0, 1], 1, 4).is_nan());
        assert!(spike_train_entropy(&[1, 0, 1], 1, 0).is_nan());
        assert!(spike_train_entropy(&[1, 0, 1], 0, 1).is_nan());
    }

    // ── noise_entropy ───────────────────────────────────────────────

    /// The repeats 1 1 0 and 0 1 0 differ in one of three bins, and in one of two words of two.
    #[test]
    fn noise_entropy_compares_the_repeats_at_the_same_time() {
        let train = [1, 1, 0, 0, 1, 0, 1];
        assert_near(noise_entropy(&train, 2, 1, 1), 1.0 / 3.0);
        assert_near(noise_entropy(&train, 2, 1, 2), 0.5);
        // A lively train that is the same in all repeats has no noise.
        assert_near(noise_entropy(&[1, 0, 0, 1, 1, 0].repeat(4), 4, 1, 2), 0.0);
    }

    #[test]
    fn noise_entropy_needs_repeats_of_a_word() {
        let train = [1; 20];
        for (trials, bin_size, length) in [(1, 1, 1), (2, 0, 1), (2, 1, 0), (2, 5, 3), (21, 1, 1)] {
            assert!(noise_entropy(&train, trials, bin_size, length).is_nan());
        }
    }

    // ── stimulus_specific_information ───────────────────────────────

    /// Response 0 names stimulus 3 and tells 1 bit. Response 7 leaves one chance in three and tells
    /// `1 - H(1/3)`.
    #[test]
    fn stimulus_specific_information_by_hand() {
        let left = 3.0_f64.log2() - 2.0 / 3.0;
        let bits = stimulus_specific_information(&[7.0, 7.0, 0.0, 7.0], &[8, 3, 3, 8]);
        assert_eq!(bits.len(), 2);
        assert_near(bits[0], (1.0 + 1.0 - left) / 2.0);
        assert_near(bits[1], 1.0 - left);
        // The mean is the mutual information H(S) + H(R) - H(S, R).
        assert_near((bits[0] + bits[1]) / 2.0, 1.0 + QUARTER - 1.5);
    }

    #[test]
    fn stimulus_specific_information_of_equal_responses_is_zero() {
        let bits = stimulus_specific_information(&[0.0, -0.0, 0.0, -0.0], &[1, 2, 2, 1]);
        assert_eq!(bits.len(), 2);
        bits.iter().for_each(|&value| assert_near(value, 0.0));
        assert!(stimulus_specific_information(&[], &[]).is_empty());
    }

    // ── kozachenko_leonenko_mi ──────────────────────────────────────

    /// The noise makes one of the two distances to the nearest neighbour the larger one, so the
    /// neighbour is counted once for each point: `H(0) + H(2) - H(1)` with harmonic numbers.
    #[test]
    fn neighbours_of_three_points_by_hand() {
        let x = [0.0, 1.0, 3.0];
        assert_near(kozachenko_leonenko_mi(&x, &x, 1), 0.5);
        assert_near(kozachenko_leonenko_mi(&[x[0], x[1], x[2], 9.0], &x, 1), 0.5);
    }

    /// Normal variables with the correlation `r` have `-ln(1 - r^2) / 2` nats. The estimate from
    /// 1000 independent samples scatters by 0.02, and the limit is five times that.
    #[test]
    fn mutual_information_of_normal_variables() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let mut draw = || -> Vec<f64> {
            let normal = |_| rng.sample::<f64, _>(StandardNormal);
            (0..1000).map(normal).collect()
        };
        let (x, noise) = (draw(), draw());
        for r in [0.0_f64, 0.6, 0.9] {
            let pairs = x.iter().zip(&noise);
            let y: Vec<f64> = pairs
                .map(|(a, b)| r * a + (1.0 - r * r).sqrt() * b)
                .collect();
            let wanted = -0.5 * (1.0 - r * r).ln();
            let nats = kozachenko_leonenko_mi(&x, &y, 3);
            assert!((nats - wanted).abs() < 0.1, "{nats} is not {wanted}");
        }
    }

    /// Two values that come in equal pairs tell one bit. The estimate from 1000 of them scatters by
    /// 0.02, and the limit is five times that.
    #[test]
    fn mutual_information_of_values_that_repeat() {
        let x: Vec<f64> = (0..1000).map(|i| f64::from(i % 2)).collect();
        let nats = kozachenko_leonenko_mi(&x, &x, 3);
        assert!((nats - 2.0_f64.ln()).abs() < 0.1, "{nats}");
    }

    #[test]
    fn neighbours_need_enough_finite_samples() {
        let x = [0.0, 1.0, 3.0];
        assert!(kozachenko_leonenko_mi(&x, &x, 3).is_nan());
        assert!(kozachenko_leonenko_mi(&x, &x, 0).is_nan());
        assert!(kozachenko_leonenko_mi(&x, &[0.0, f64::NAN, 1.0], 1).is_nan());
        assert!(kozachenko_leonenko_mi(&[4.0; 9], &[4.0; 9], 1).is_finite());
    }

    // ── time_rescaling_ks_test ──────────────────────────────────────

    /// Integrals of 1 between all spikes put every `z` at `1 - 1/e`, which is farthest from the
    /// start of the distribution. The rate `2 t` reaches them at the roots of whole numbers.
    #[test]
    fn rescaled_times_of_a_clock() {
        let wanted = 1.0 - (-1.0_f64).exp();
        let even: Vec<f64> = (1..=10).map(|k| f64::from(k) * 0.01).collect();
        let (statistic, passes) = time_rescaling_ks_test(&even, |_| 100.0, 0.0, 1.0);
        assert_near(statistic, wanted);
        assert!(!passes);
        let roots: Vec<f64> = (1..=10).rev().map(|k| f64::from(k).sqrt()).collect();
        assert_near(
            time_rescaling_ks_test(&roots, |t| 2.0 * t, 0.0, 4.0).0,
            wanted,
        );
    }

    /// Intervals at the middle of each tenth of the exponential distribution are half a step away.
    #[test]
    fn rescaled_times_that_fill_the_distribution() {
        let mut time = 0.0;
        let times: Vec<f64> = (0..10)
            .map(|k| {
                time -= (1.0 - (f64::from(k) + 0.5) / 10.0).ln();
                time
            })
            .collect();
        let (statistic, passes) = time_rescaling_ks_test(&times, |_| 1.0, 0.0, 100.0);
        assert_near(statistic, 0.05);
        assert!(passes);
    }

    #[test]
    fn rescaling_needs_five_spikes_and_a_rate() {
        let times = [0.1, 0.2, 0.3, 0.4, 5.0, f64::NAN];
        let (statistic, passes) = time_rescaling_ks_test(&times, |_| 9.0, 0.0, 1.0);
        assert!(statistic.is_nan() && !passes);
        let (statistic, passes) = time_rescaling_ks_test(&times, |_| f64::NAN, 0.0, 9.0);
        assert!(statistic.is_nan() && !passes);
    }
}
