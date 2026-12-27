// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike train variability and regularity measures

use super::basic::isi;
use super::correlation::steps_within;

/// Coefficient of variation of the inter-spike intervals: their standard deviation over their mean.
///
/// 1 for a long Poisson train, 0 for a regular one. NaN with fewer than two intervals.
pub fn cv_isi(binary_train: &[i32], dt: f64) -> f64 {
    let intervals = isi(binary_train, dt);
    if intervals.len() < 2 {
        return f64::NAN;
    }
    let mu: f64 = intervals.iter().sum::<f64>() / intervals.len() as f64;
    if mu == 0.0 {
        return f64::NAN;
    }
    let var: f64 =
        intervals.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / intervals.len() as f64;
    var.sqrt() / mu
}

/// Local coefficient of variation CV2: the mean of `2 |I_(i+1) - I_i| / (I_(i+1) + I_i)` over
/// neighbouring intervals (Holt et al. 1996, doi:10.1152/jn.1996.75.5.1806).
///
/// NaN with fewer than two intervals.
pub fn cv2(binary_train: &[i32], dt: f64) -> f64 {
    let intervals = isi(binary_train, dt);
    if intervals.len() < 2 {
        return f64::NAN;
    }
    let mut sum = 0.0;
    let mut count = 0;
    for i in 0..intervals.len() - 1 {
        let s = intervals[i] + intervals[i + 1];
        if s > 0.0 {
            sum += 2.0 * (intervals[i + 1] - intervals[i]).abs() / s;
            count += 1;
        }
    }
    if count == 0 {
        f64::NAN
    } else {
        sum / count as f64
    }
}

/// Local variation LV: three times the mean of `((I_(i+1) - I_i) / (I_(i+1) + I_i))^2` over
/// neighbouring intervals (Shinomoto et al. 2003, doi:10.1162/089976603322518759).
///
/// 1 for a long Poisson train, 0 for a regular one. NaN with fewer than two intervals.
pub fn local_variation(binary_train: &[i32], dt: f64) -> f64 {
    let intervals = isi(binary_train, dt);
    let n = intervals.len();
    if n < 2 {
        return f64::NAN;
    }
    let mut sum = 0.0;
    let mut count = 0;
    for i in 0..n - 1 {
        let s = intervals[i] + intervals[i + 1];
        if s > 0.0 {
            let d = intervals[i + 1] - intervals[i];
            sum += (d / s) * (d / s);
            count += 1;
        }
    }
    if count == 0 {
        f64::NAN
    } else {
        3.0 / (n - 1) as f64 * sum
    }
}

/// Revised local variation LvR, the local variation with a term for the refractory period `R`:
///
/// `LvR = 3 < (1 - 4 I_i I_(i+1) / (I_i + I_(i+1))^2) (1 + 4 R / (I_i + I_(i+1))) >`
///
/// (Shinomoto et al. 2009, doi:10.1371/journal.pcbi.1000433, equation 3, which takes 5 ms for `R`).
/// NaN with fewer than two intervals.
pub fn lvr(binary_train: &[i32], dt: f64, refractoriness_ms: f64) -> f64 {
    let intervals = isi(binary_train, dt);
    let n = intervals.len();
    if n < 2 {
        return f64::NAN;
    }
    let r = refractoriness_ms / 1000.0;
    let mut result = 0.0;
    let mut count = 0;
    for i in 0..n - 1 {
        let s = intervals[i] + intervals[i + 1];
        if s <= 0.0 {
            continue;
        }
        let ratio = 4.0 * intervals[i] * intervals[i + 1] / (s * s);
        result += (1.0 - ratio) * (1.0 + 4.0 * r / s);
        count += 1;
    }
    if count == 0 {
        f64::NAN
    } else {
        3.0 * result / count as f64
    }
}

/// Fano factor: the variance of the spike counts in consecutive windows over their mean.
///
/// A window holds the whole steps that fit into it, one at least, and each entry of the train counts
/// as that many spikes. NaN without a spike, for a train shorter than a window and for a window or
/// step without a meaning.
pub fn fano_factor(binary_train: &[i32], window_ms: f64, dt: f64) -> f64 {
    let Ok(steps) = steps_within(window_ms, dt * 1000.0) else {
        return f64::NAN;
    };
    let window_steps = steps.max(1);
    let n = binary_train.len();
    if n < window_steps {
        return f64::NAN;
    }
    let n_windows = n / window_steps;
    let counts: Vec<f64> = (0..n_windows)
        .map(|i| {
            binary_train[i * window_steps..(i + 1) * window_steps]
                .iter()
                .map(|&s| s as f64)
                .sum()
        })
        .collect();
    let mu: f64 = counts.iter().sum::<f64>() / counts.len() as f64;
    if mu == 0.0 {
        return f64::NAN;
    }
    let var: f64 = counts.iter().map(|&c| (c - mu) * (c - mu)).sum::<f64>() / counts.len() as f64;
    var / mu
}

/// Number of values in each of `bins` equal bins from the smallest value to the largest.
///
/// A value on an edge belongs to the bin above it, the largest one to the last bin. Values that are
/// all equal lie in the middle of a range of length 1.
pub(super) fn histogram(values: &[f64], bins: usize) -> Vec<usize> {
    let mut first = values.iter().copied().fold(f64::INFINITY, f64::min);
    let mut last = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if first == last {
        (first, last) = (first - 0.5, last + 0.5);
    }
    let width = (last - first) / bins as f64;
    let edges: Vec<f64> = (0..bins).map(|k| first + k as f64 * width).collect();
    let mut counts = vec![0; bins];
    for value in values {
        counts[edges.partition_point(|edge| edge <= value) - 1] += 1;
    }
    counts
}

/// Shannon entropy in bits of a histogram of the inter-spike intervals.
///
/// The bins divide the range from the shortest to the longest interval of the train, so the entropy
/// says how evenly the intervals fill this range. It is `log2(bins)` when they do so evenly and 0 for
/// a regular train. NaN with fewer than two intervals and without bins.
pub fn isi_entropy(binary_train: &[i32], bins: usize) -> f64 {
    // In steps, because rounding of seconds would divide equal intervals between two bins.
    let intervals = isi(binary_train, 1.0);
    if intervals.len() < 2 || bins == 0 {
        return f64::NAN;
    }
    let total = intervals.len() as f64;
    let shares = histogram(&intervals, bins).into_iter();
    shares
        .filter(|&count| count > 0)
        .map(|count| count as f64 / total)
        .map(|share| share * (1.0 / share).log2())
        .sum()
}

/// Lempel-Ziv (1976) complexity: the number of words, divided by `N / log2(N)`.
///
/// Each word is the shortest one that does not occur before; an earlier occurrence begins at any
/// step before the word and may reach into it (doi:10.1109/TIT.1976.1055501). Near 1 for a long
/// random train with a spike in half of the steps, 0 for a train without steps.
pub fn lempel_ziv_complexity(binary_train: &[i32]) -> f64 {
    let n = binary_train.len();
    if n == 0 {
        return 0.0;
    }
    let s: Vec<bool> = binary_train.iter().map(|&x| x > 0).collect();
    let (mut words, mut start) = (0_usize, 0_usize);
    while start < n {
        let seen = (0..start)
            .map(|origin| {
                let pairs = s[origin..].iter().zip(&s[start..]);
                pairs.take_while(|(a, b)| a == b).count()
            })
            .max()
            .unwrap_or(0);
        words += 1;
        start += seen + 1;
    }
    words as f64 * (n as f64).max(2.0).log2() / n as f64
}

/// The entries of a train as numbers, and their standard deviation.
fn series(binary_train: &[i32]) -> (Vec<f64>, f64) {
    let x: Vec<f64> = binary_train.iter().map(|&v| f64::from(v)).collect();
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (x, variance.sqrt())
}

/// Approximate entropy ApEn of Pincus (1991), `phi(m) - phi(m + 1)`, in nats.
///
/// `phi(m)` is the mean logarithm of the share of all stretches of `m` steps that differ from one of
/// them by at most `r` in each step; a stretch matches itself (doi:10.1073/pnas.88.6.2297). The
/// tolerance `r` is `r_factor` standard deviations, and 0.01 where that is not above zero. NaN for
/// fewer than `m + 2` steps.
pub fn approximate_entropy(binary_train: &[i32], m: usize, r_factor: f64) -> f64 {
    if binary_train.len() < m.saturating_add(2) {
        return f64::NAN;
    }
    let (x, deviation) = series(binary_train);
    let r = match r_factor * deviation {
        r if r <= 0.0 => 0.01,
        r => r,
    };
    let phi = |length: usize| -> f64 {
        let stretches = x.len() - length + 1;
        let close = |i: usize, j: usize| (0..length).all(|k| (x[i + k] - x[j + k]).abs() <= r);
        let share = |i: usize| (0..stretches).filter(|&j| close(i, j)).count() as f64;
        let logarithms = (0..stretches).map(|i| (share(i) / stretches as f64 + 1e-30).ln());
        logarithms.sum::<f64>() / stretches as f64
    };
    phi(m) - phi(m + 1)
}

/// Sample entropy of Richman & Moorman (2000), `-ln(A / B)`, in nats.
///
/// `B` counts the pairs of stretches of `m` steps that differ by at most `r` in each step, `A` those
/// that match in the next step too. Both take the same `N - m` stretches
/// (doi:10.1152/ajpheart.2000.278.6.H2039). The tolerance `r` is `r_factor` standard deviations.
/// Infinite without a longer match, NaN without any match and for fewer than `m + 2` steps.
pub fn sample_entropy(binary_train: &[i32], m: usize, r_factor: f64) -> f64 {
    if binary_train.len() < m.saturating_add(2) {
        return f64::NAN;
    }
    let (x, deviation) = series(binary_train);
    let r = r_factor * deviation;
    let stretches: Vec<&[f64]> = x.windows(m + 1).collect();
    let (mut matches, mut longer) = (0_usize, 0_usize);
    for (i, a) in stretches.iter().enumerate() {
        for b in &stretches[i + 1..] {
            let close = |k: usize| (a[k] - b[k]).abs() <= r;
            if (0..m).all(close) {
                matches += 1;
                longer += usize::from(close(m));
            }
        }
    }
    if matches == 0 {
        return f64::NAN;
    }
    (matches as f64 / longer as f64).ln()
}

/// Permutation entropy of Bandt & Pompe (2002, doi:10.1103/PhysRevLett.88.174102), from 0 to 1.
///
/// Each window of `order` samples `delay` steps apart is reduced to the order of its samples, equal
/// ones by position. The Shannon entropy of these patterns is divided by its largest value,
/// `log2(order!)`; one sample has no order, so `order` 1 gives 0. NaN for a train of fewer than
/// `order * delay` steps and for an `order` or `delay` of 0.
pub fn permutation_entropy(binary_train: &[i32], order: usize, delay: usize) -> f64 {
    let covered = order.checked_mul(delay).filter(|&steps| steps > 0);
    if !covered.is_some_and(|steps| steps <= binary_train.len()) {
        return f64::NAN;
    }
    if order == 1 {
        return 0.0;
    }
    let span = (order - 1) * delay;
    let n_patterns = binary_train.len() - span;
    let mut pattern_counts = std::collections::HashMap::new();
    for start in 0..n_patterns {
        let mut pattern: Vec<usize> = (0..order).collect();
        pattern.sort_unstable_by_key(|&offset| (binary_train[start + offset * delay], offset));
        *pattern_counts.entry(pattern).or_insert(0usize) += 1;
    }
    let total = n_patterns as f64;
    let h = pattern_counts
        .values()
        .map(|&count| {
            let probability = count as f64 / total;
            -probability * probability.log2()
        })
        .sum::<f64>();
    let h_max = (2..=order).map(|value| (value as f64).log2()).sum::<f64>();
    (h / h_max).clamp(0.0, 1.0)
}

/// Scaling exponent of a detrended fluctuation analysis (Peng et al. 1994,
/// doi:10.1103/PhysRevE.49.1685).
///
/// The train without its mean is summed up, cut into windows and freed from a straight line in each.
/// The exponent is the slope of the logarithm of what remains, as a root mean square, against that
/// of the window: 0.5 without correlation, more with a positive one over long times. The windows
/// grow from `min_window` steps by half to a quarter of the train. NaN with fewer than two of them
/// and for a `min_window` below 3, because a line fits two steps without a remainder.
pub fn hurst_exponent(binary_train: &[i32], min_window: usize) -> f64 {
    let x: Vec<f64> = binary_train.iter().map(|&v| v as f64).collect();
    let n = x.len();
    if min_window < 3 || n / 4 < min_window {
        return f64::NAN;
    }
    let mean: f64 = x.iter().sum::<f64>() / n as f64;
    let y: Vec<f64> = x
        .iter()
        .scan(0.0, |acc, &v| {
            *acc += v - mean;
            Some(*acc)
        })
        .collect();

    let mut scales = Vec::new();
    let mut flucts = Vec::new();
    let mut s = min_window;
    while s <= n / 4 {
        let n_seg = n / s;
        let mut f2 = 0.0;
        for seg in 0..n_seg {
            let chunk = &y[seg * s..(seg + 1) * s];
            // Linear detrend via least squares
            let (slope, intercept) = linear_fit(chunk);
            let mut mse = 0.0;
            for (i, &v) in chunk.iter().enumerate() {
                let trend = slope * i as f64 + intercept;
                mse += (v - trend) * (v - trend);
            }
            f2 += mse / s as f64;
        }
        f2 /= n_seg as f64;
        scales.push(s as f64);
        flucts.push(f2.sqrt());
        s += s / 2;
    }
    if scales.len() < 2 {
        return f64::NAN;
    }
    let log_s: Vec<f64> = scales.iter().map(|&s| s.ln()).collect();
    let log_f: Vec<f64> = flucts.iter().map(|&f| (f + 1e-30).ln()).collect();
    linear_fit_slope(&log_s, &log_f)
}

/// Simple linear regression: returns (slope, intercept).
fn linear_fit(y: &[f64]) -> (f64, f64) {
    let n = y.len() as f64;
    let sx: f64 = (0..y.len()).map(|i| i as f64).sum();
    let sy: f64 = y.iter().sum();
    let sxx: f64 = (0..y.len()).map(|i| (i as f64) * (i as f64)).sum();
    let sxy: f64 = y.iter().enumerate().map(|(i, &v)| i as f64 * v).sum();
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-30 {
        return (0.0, sy / n);
    }
    let slope = (n * sxy - sx * sy) / denom;
    let intercept = (sy - slope * sx) / n;
    (slope, intercept)
}

/// Slope from linear regression of y on x.
fn linear_fit_slope(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let sx: f64 = x.iter().sum();
    let sy: f64 = y.iter().sum();
    let sxx: f64 = x.iter().map(|&v| v * v).sum();
    let sxy: f64 = x.iter().zip(y.iter()).map(|(&xi, &yi)| xi * yi).sum();
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-30 {
        return f64::NAN;
    }
    (n * sxy - sx * sy) / denom
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spikes at the steps 0, 1 and 4: intervals of 1 and 3 steps.
    const UNEVEN: [i32; 5] = [1, 1, 0, 0, 1];

    fn assert_near(value: f64, wanted: f64) {
        assert!((value - wanted).abs() < 1e-12, "{value} is not {wanted}");
    }

    /// Mean 2, deviation 1, difference 2 and sum 4.
    #[test]
    fn intervals_of_one_and_three_steps_by_hand() {
        assert_near(cv_isi(&UNEVEN, 0.001), 0.5);
        assert_near(cv2(&UNEVEN, 0.001), 1.0);
        assert_near(local_variation(&UNEVEN, 0.001), 0.75);
        assert_near(lvr(&UNEVEN, 0.001, 0.0), 0.75);
        assert_near(lvr(&UNEVEN, 0.001, 5.0), 0.75 * 6.0);
    }

    #[test]
    fn interval_measures_need_two_intervals_with_a_length() {
        let revised: fn(&[i32], f64) -> f64 = |train, dt| lvr(train, dt, 5.0);
        for measure in [cv_isi, cv2, local_variation, revised] {
            assert!(measure(&[0, 1, 0, 1], 0.001).is_nan());
            assert!(measure(&[], 0.001).is_nan());
            assert!(measure(&UNEVEN, 0.0).is_nan());
        }
    }

    /// Counts of 2 and 0 in windows of two steps: mean 1 and variance 1.
    #[test]
    fn fano_factor_takes_the_whole_steps_of_a_window() {
        assert_near(fano_factor(&[1, 1, 0, 0], 2.0, 0.001), 1.0);
        assert_near(fano_factor(&[1, 1, 0, 0], 2.9, 0.001), 1.0);
        assert_near(fano_factor(&[1, 1, 0, 0, 5], 2.0, 0.001), 1.0);
        // 0.3 / 0.1 falls short of 3 in floats: counts of 3 and 0.
        assert_near(fano_factor(&[1, 1, 1, 0, 0, 0], 0.3, 0.0001), 1.5);
    }

    #[test]
    fn fano_factor_of_useless_input() {
        assert!(fano_factor(&[1, 1], 3.0, 0.001).is_nan());
        assert!(fano_factor(&[0; 6], 3.0, 0.001).is_nan());
        assert!(fano_factor(&[1; 6], 3.0, 0.0).is_nan());
        assert!(fano_factor(&[1; 6], -3.0, 0.001).is_nan());
    }

    #[test]
    fn histogram_puts_an_edge_into_the_bin_above_it() {
        assert_eq!(histogram(&[1.0, 2.0, 2.0, 3.0], 2), [1, 3]);
        assert_eq!(histogram(&[7.0, 7.0], 5), [0, 0, 2, 0, 0]);
        assert_eq!(histogram(&[-1.0, 0.0, 0.25, 1.0], 4), [1, 0, 2, 1]);
    }

    /// Spikes at 0, 1, 3, 6 and 10: one interval each of 1, 2, 3 and 4 steps.
    #[test]
    fn isi_entropy_of_evenly_filled_bins() {
        let train = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1];
        assert_near(isi_entropy(&train, 4), 2.0);
        assert_near(isi_entropy(&train, 2), 1.0);
        assert_eq!(isi_entropy(&train, 1), 0.0);
        assert_eq!(isi_entropy(&[1; 9], 20), 0.0);
        assert!(isi_entropy(&train, 0).is_nan());
        assert!(isi_entropy(&[1, 0, 1], 4).is_nan());
    }

    /// The parsings of two sequences printed in doi:10.1186/1743-0003-8-13, six words each.
    #[test]
    fn lempel_ziv_counts_the_words_of_the_published_examples() {
        for text in ["0001101001000101", "1011110100010"] {
            let train: Vec<i32> = text.bytes().map(|c| i32::from(c - b'0')).collect();
            let n = train.len() as f64;
            assert_near(lempel_ziv_complexity(&train), 6.0 / (n / n.log2()));
        }
    }

    /// `1` and then a copy of it to the end: two words. `0`, `1` and a copy: three.
    #[test]
    fn lempel_ziv_of_regular_trains() {
        let limit = 100.0 / 100.0_f64.log2();
        assert_near(lempel_ziv_complexity(&[1; 100]) * limit, 2.0);
        let alternating: Vec<i32> = (0..100).map(|i| i % 2).collect();
        assert_near(lempel_ziv_complexity(&alternating) * limit, 3.0);
        assert_eq!(lempel_ziv_complexity(&[]), 0.0);
        assert_eq!(lempel_ziv_complexity(&[1]), 1.0);
    }

    /// Of the five pairs of 0 1 0 1 0 1 three are 0 1 and two 1 0; its four triples are two and two.
    #[test]
    fn approximate_entropy_of_an_alternating_train_by_hand() {
        let pairs = (3.0 * 0.6_f64.ln() + 2.0 * 0.4_f64.ln()) / 5.0;
        for r_factor in [0.2, 0.0, -1.0] {
            let entropy = approximate_entropy(&[0, 1, 0, 1, 0, 1], 2, r_factor);
            assert_near(entropy, pairs - 0.5_f64.ln());
        }
        assert_near(approximate_entropy(&[1; 20], 2, 0.2), 0.0);
        assert!(approximate_entropy(&[0, 1, 0], 2, 0.2).is_nan());
        assert!(approximate_entropy(&[0, 1, 0], usize::MAX, 0.2).is_nan());
    }

    /// 0 1 0 1 0 1 has 2 pairs of matching stretches, and both go on alike. In 0 0 1 0 0 0 the
    /// stretch 0 0 comes at steps 0 and 3 and goes on with 1 and 0.
    #[test]
    fn sample_entropy_of_short_series_by_hand() {
        assert_eq!(sample_entropy(&[0, 1, 0, 1, 0, 1], 2, 0.2), 0.0);
        let parting = [0, 0, 1, 0, 0, 0];
        assert_eq!(sample_entropy(&parting, 2, 0.2), f64::INFINITY);
        assert!(sample_entropy(&[0, 1, 2, 3], 2, 0.2).is_nan());
        assert!(sample_entropy(&[0, 1, 0], 2, 0.2).is_nan());
        assert!(sample_entropy(&parting, usize::MAX, 0.2).is_nan());
    }

    /// With `m = 1` in 0 0 0 1 0 0: six pairs of the four zeros that have a next step, three of
    /// them with the same next step.
    #[test]
    fn sample_entropy_counts_both_lengths_over_the_same_stretches() {
        assert_near(sample_entropy(&[0, 0, 0, 1, 0, 0], 1, 0.2), 2.0_f64.ln());
    }

    /// Three rises and two falls.
    #[test]
    fn permutation_entropy_of_an_alternating_train_by_hand() {
        let wanted = 0.6 * (5.0_f64 / 3.0).log2() + 0.4 * 2.5_f64.log2();
        assert_near(permutation_entropy(&[0, 1, 0, 1, 0, 1], 2, 1), wanted);
        assert_eq!(permutation_entropy(&[0, 1, 0, 1, 0, 1], 1, 1), 0.0);
        assert!(permutation_entropy(&[0, 1, 0, 1, 0], 3, 2).is_nan());
    }

    /// The sum of an even growth is a parabola `t^2 / 2`; without a line `s` steps of it keep
    /// `sqrt((s^2 - 1)(s^2 - 4) / 720)`, which grows with the square of `s`.
    #[test]
    fn hurst_exponent_of_an_even_growth_is_two() {
        let growth: Vec<i32> = (0..2000).collect();
        let exponent = hurst_exponent(&growth, 20);
        assert!((exponent - 2.0).abs() < 0.01, "{exponent}");
    }

    /// The sum of an alternating train goes up and down by a half and does not wander.
    #[test]
    fn hurst_exponent_of_an_alternating_train_is_zero() {
        let train: Vec<i32> = (0..2000).map(|i| i % 2).collect();
        let exponent = hurst_exponent(&train, 20);
        assert!(exponent.abs() < 0.01, "{exponent}");
    }

    #[test]
    fn hurst_exponent_needs_two_windows_that_a_line_does_not_fill() {
        assert!(hurst_exponent(&[1; 39], 10).is_nan());
        assert!(hurst_exponent(&[1; 40], 10).is_nan());
        assert!(hurst_exponent(&[1; 60], 10).is_finite());
        for min_window in [0, 2, usize::MAX] {
            assert!(hurst_exponent(&[1; 100], min_window).is_nan());
        }
    }
}
