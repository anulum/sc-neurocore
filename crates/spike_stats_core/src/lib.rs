// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike Stats Core (Rust)
// Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)

//! High-performance spike train distance and correlation metrics.
//!
//! Provides Rust implementations of the computationally intensive
//! spike train analysis functions from `sc_neurocore.analysis.spike_stats`.
//!
//! ## References
//! - Van Rossum (2001) — exponential kernel distance
//! - Victor & Purpura (1996) — edit distance
//! - Kreuz et al. (2007, 2013, 2015) — ISI, SPIKE, SPIKE-sync
//! - Schreiber et al. (2003) — Gaussian-smoothed correlation
//! - Hunter & Milton (2003) — coincidence similarity

// The crate's own code needs no unsafe code. The PyO3 bindings behind `pyo3_bindings` expand to unsafe FFI glue,
// so the forbid applies to every build without them.
#![cfg_attr(not(feature = "pyo3_bindings"), forbid(unsafe_code))]

mod synchrony;

pub use synchrony::{hunter_milton_similarity, isi_distance, spike_distance, spike_sync};

// ---------------------------------------------------------------------------
// Distance metrics
// ---------------------------------------------------------------------------

/// Van Rossum (2001) distance of two trains filtered with an exponential.
///
/// The root of the integral of the squared difference over all time, divided by the time constant:
/// one spike more or less gives `sqrt(1/2)`. NaN without a positive time constant.
pub fn van_rossum_distance(train_a: &[f64], train_b: &[f64], dt: f64, tau_ms: f64) -> f64 {
    let tau = tau_ms / 1000.0;
    if tau <= 0.0 {
        return f64::NAN;
    }
    let decay = (-dt / tau).exp();
    let (mut difference, mut squares) = (0.0_f64, 0.0_f64);
    for (a, b) in train_a.iter().zip(train_b) {
        difference = decay * difference + a - b;
        squares += difference * difference;
    }
    // Between two steps the difference decays; after the last one it does so for ever.
    let integral = (1.0 - decay * decay) * squares + (decay * difference).powi(2);
    (integral / 2.0).sqrt()
}

/// Victor-Purpura (1996) edit distance between spike time arrays.
///
/// O(na * nb) dynamic programming. `cost_per_s` is the q parameter
/// (cost of shifting one spike by 1 second).
pub fn victor_purpura_distance(times_a: &[f64], times_b: &[f64], cost_per_s: f64) -> f64 {
    let na = times_a.len();
    let nb = times_b.len();
    if na == 0 {
        return nb as f64;
    }
    if nb == 0 {
        return na as f64;
    }

    let cols = nb + 1;
    let mut d = vec![0.0f64; (na + 1) * cols];

    for i in 0..=na {
        d[i * cols] = i as f64;
    }
    for (j, slot) in d.iter_mut().enumerate().take(nb + 1) {
        *slot = j as f64;
    }

    for i in 1..=na {
        for j in 1..=nb {
            let shift_cost = cost_per_s * (times_a[i - 1] - times_b[j - 1]).abs();
            let del = d[(i - 1) * cols + j] + 1.0;
            let ins = d[i * cols + (j - 1)] + 1.0;
            let sub = d[(i - 1) * cols + (j - 1)] + shift_cost;
            d[i * cols + j] = del.min(ins).min(sub);
        }
    }

    d[na * cols + nb]
}

/// All-pairs Victor-Purpura distance matrix for N spike trains.
///
/// Returns flat N×N row-major matrix.
pub fn multi_neuron_victor_purpura(spike_times_list: &[Vec<f64>], cost_per_s: f64) -> Vec<f64> {
    let n = spike_times_list.len();
    let mut mat = vec![0.0f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = victor_purpura_distance(&spike_times_list[i], &spike_times_list[j], cost_per_s);
            mat[i * n + j] = d;
            mat[j * n + i] = d;
        }
    }
    mat
}

/// Earth mover's distance between spike time distributions.
pub fn earth_movers_distance(
    times_a: &[f64],
    times_b: &[f64],
    t_start: f64,
    t_end: f64,
    n_bins: usize,
) -> f64 {
    if n_bins == 0 {
        return 0.0;
    }
    let bin_width = (t_end - t_start) / n_bins as f64;

    let mut ha = vec![0.0f64; n_bins];
    let mut hb = vec![0.0f64; n_bins];

    for &t in times_a {
        let idx = ((t - t_start) / bin_width) as usize;
        if idx < n_bins {
            ha[idx] += 1.0;
        }
    }
    for &t in times_b {
        let idx = ((t - t_start) / bin_width) as usize;
        if idx < n_bins {
            hb[idx] += 1.0;
        }
    }

    let sa: f64 = ha.iter().sum();
    let sb: f64 = hb.iter().sum();
    if sa > 0.0 {
        for x in ha.iter_mut() {
            *x /= sa;
        }
    }
    if sb > 0.0 {
        for x in hb.iter_mut() {
            *x /= sb;
        }
    }

    let mut cum_a = 0.0;
    let mut cum_b = 0.0;
    let mut sum = 0.0;
    for i in 0..n_bins {
        cum_a += ha[i];
        cum_b += hb[i];
        sum += (cum_a - cum_b).abs();
    }
    sum * bin_width
}

// ---------------------------------------------------------------------------
// Correlation metrics
// ---------------------------------------------------------------------------

/// Cross-correlation histogram between two spike time arrays.
pub fn cross_correlation(
    times_a: &[f64],
    times_b: &[f64],
    bin_size: f64,
    max_lag: f64,
) -> Vec<f64> {
    let n_bins = (2.0 * max_lag / bin_size).ceil() as usize + 1;
    let mut hist = vec![0.0f64; n_bins];

    for &ta in times_a {
        for &tb in times_b {
            let lag = ta - tb;
            if lag.abs() <= max_lag {
                let idx = ((lag + max_lag) / bin_size) as usize;
                if idx < n_bins {
                    hist[idx] += 1.0;
                }
            }
        }
    }
    hist
}

/// Event synchronization (Quiroga et al. 2002).
pub fn event_synchronization(times_a: &[f64], times_b: &[f64], tau: f64) -> f64 {
    if times_a.is_empty() || times_b.is_empty() {
        return 0.0;
    }
    let mut count = 0usize;
    for &ta in times_a {
        for &tb in times_b {
            if (ta - tb).abs() < tau {
                count += 1;
            }
        }
    }
    let norm = ((times_a.len() * times_b.len()) as f64).sqrt();
    if norm == 0.0 {
        0.0
    } else {
        count as f64 / norm
    }
}

/// Spike-Time Tiling Coefficient (Cutts & Eglen, 2014).
pub fn spike_time_tiling_coefficient(
    times_a: &[f64],
    times_b: &[f64],
    dt: f64,
    t_start: f64,
    t_end: f64,
) -> f64 {
    let duration = t_end - t_start;
    if duration <= 0.0 || times_a.is_empty() || times_b.is_empty() {
        return 0.0;
    }

    let ta = 2.0 * dt * times_a.len() as f64 / duration;
    let tb = 2.0 * dt * times_b.len() as f64 / duration;

    let ta = ta.min(1.0);
    let tb = tb.min(1.0);

    let mut p = 0usize;

    for &a in times_a {
        for &b in times_b {
            if (a - b).abs() <= dt {
                p += 1;
                break;
            }
        }
    }

    let pa = p as f64 / times_a.len() as f64;
    let denom = 1.0 - ta * tb;
    if denom.abs() < 1e-30 {
        0.0
    } else {
        0.5 * (pa - tb) / denom + 0.5
    }
}

/// Coincidence index: fraction of spikes in A that have a nearest
/// neighbour in B within `window`.
pub fn coincidence_index(times_a: &[f64], times_b: &[f64], window: f64) -> f64 {
    if times_a.is_empty() {
        return 0.0;
    }
    let mut count = 0usize;
    for &a in times_a {
        for &b in times_b {
            if (a - b).abs() <= window {
                count += 1;
                break;
            }
        }
    }
    count as f64 / times_a.len() as f64
}

// ---------------------------------------------------------------------------
// Variability metrics
// ---------------------------------------------------------------------------

/// Lempel-Ziv (1976) complexity: the number of words, divided by `N / log2(N)`.
///
/// Each word is the shortest one that does not occur before; an earlier occurrence begins at any
/// step before the word and may reach into it. 0 for a train without steps.
pub fn lempel_ziv_complexity(binary_train: &[u8]) -> f64 {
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

/// Approximate entropy (ApEn). Pincus 1991.
/// O(N²) template matching.
pub fn approximate_entropy(data: &[f64], m: usize, r: f64) -> f64 {
    let n = data.len();
    if n < m + 2 {
        return f64::NAN;
    }

    fn phi(data: &[f64], dim: usize, r: f64) -> f64 {
        let n = data.len();
        if n < dim {
            return 0.0;
        }
        let n_templates = n - dim + 1;
        let mut log_sum = 0.0f64;
        for i in 0..n_templates {
            let mut count = 0usize;
            for j in 0..n_templates {
                let mut max_diff = 0.0f64;
                for k in 0..dim {
                    let d = (data[i + k] - data[j + k]).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                }
                if max_diff <= r {
                    count += 1;
                }
            }
            log_sum += (count as f64 / n_templates as f64 + 1e-30).ln();
        }
        log_sum / n_templates as f64
    }

    phi(data, m, r) - phi(data, m + 1, r)
}

/// Sample entropy of Richman & Moorman (2000), `-ln(A / B)`.
///
/// `B` counts the pairs of stretches of `m` steps that differ by at most `r` in each step, `A` those
/// that match in the next step too. Both take the same `N - m` stretches. Infinite without a longer
/// match, NaN without any match and for fewer than `m + 2` steps.
pub fn sample_entropy(data: &[f64], m: usize, r: f64) -> f64 {
    if data.len() < m.saturating_add(2) {
        return f64::NAN;
    }
    let stretches: Vec<&[f64]> = data.windows(m + 1).collect();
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

/// Permutation entropy (Bandt & Pompe 2002). Normalized to [0, 1].
///
/// One sample has no order, so `order` 1 gives 0. NaN for an `order` or `delay` of 0, a value that
/// is not finite and fewer than `order * delay` values.
pub fn permutation_entropy(data: &[f64], order: usize, delay: usize) -> f64 {
    let n = data.len();
    if order == 0 || delay == 0 || !data.iter().all(|v| v.is_finite()) {
        return f64::NAN;
    }
    let Some(min_len) = order.checked_mul(delay) else {
        return f64::NAN;
    };
    let Some(span) = (order - 1).checked_mul(delay) else {
        return f64::NAN;
    };
    if n < min_len || n <= span {
        return f64::NAN;
    }
    let n_patterns = n - span;

    // Encode each ordinal pattern as a unique integer
    use std::collections::HashMap;
    let mut pattern_counts: HashMap<Vec<usize>, usize> = HashMap::new();

    for i in 0..n_patterns {
        let mut window: Vec<(f64, usize)> = (0..order).map(|j| (data[i + j * delay], j)).collect();
        window.sort_by(|a, b| a.0.total_cmp(&b.0));
        let rank: Vec<usize> = {
            let mut r = vec![0usize; order];
            for (pos, &(_, orig_idx)) in window.iter().enumerate() {
                r[orig_idx] = pos;
            }
            r
        };
        *pattern_counts.entry(rank).or_insert(0) += 1;
    }

    let total = n_patterns as f64;
    let h: f64 = pattern_counts
        .values()
        .map(|&c| {
            let p = c as f64 / total;
            -p * p.log2()
        })
        .sum();

    // Compute log2(order!) directly in f64 to avoid usize overflow for order >= 21.
    let h_max: f64 = (2..=order).map(|x| (x as f64).log2()).sum();
    if h_max > 0.0 {
        h / h_max
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Information-theoretic metrics
// ---------------------------------------------------------------------------

/// First estimator of the mutual information of Kraskov et al. (2004), equation 8, in nats.
///
/// It needs values without repeats: NaN when a point has `k` others at its place, and also when `k`
/// is 0, a sample is not finite or there are not more than `k` samples. The digamma function of a
/// whole number is a harmonic number minus a constant, and the constant cancels.
pub fn kozachenko_leonenko_mi(x: &[f64], y: &[f64], k: usize) -> f64 {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    if k == 0 || n <= k || !x.iter().chain(y).all(|v| v.is_finite()) {
        return f64::NAN;
    }
    let mut harmonic = vec![0.0_f64];
    for i in 1..n {
        harmonic.push(harmonic[i - 1] + 1.0 / i as f64);
    }
    let mut total = 0.0;
    for (xi, yi) in x.iter().zip(y) {
        let dx: Vec<f64> = x.iter().map(|v| (v - xi).abs()).collect();
        let dy: Vec<f64> = y.iter().map(|v| (v - yi).abs()).collect();
        let mut distances: Vec<f64> = dx.iter().zip(&dy).map(|(a, b)| a.max(*b)).collect();
        // The point itself comes first at distance 0, and it is not one of the points counted.
        let radius = *distances.select_nth_unstable_by(k, f64::total_cmp).1;
        if radius == 0.0 {
            return f64::NAN;
        }
        let closer = |d: &[f64]| d.iter().filter(|&&v| v < radius).count() - 1;
        total += harmonic[closer(&dx)] + harmonic[closer(&dy)];
    }
    (harmonic[k - 1] + harmonic[n - 1] - total / n as f64).max(0.0)
}

/// Spike train entropy via binary word analysis (Strong et al. 1998).
///
/// Computes Shannon entropy of binary word distribution.
pub fn spike_train_entropy(binned: &[u8], word_length: usize) -> f64 {
    let n = binned.len();
    if word_length == 0 || word_length > 64 || n < word_length {
        return f64::NAN;
    }
    let n_words = n - word_length + 1;
    use std::collections::HashMap;
    let mut counts: HashMap<u64, usize> = HashMap::new();

    for i in 0..n_words {
        let mut w: u64 = 0;
        for j in 0..word_length {
            w = w * 2 + if binned[i + j] > 0 { 1 } else { 0 };
        }
        *counts.entry(w).or_insert(0) += 1;
    }

    let total = n_words as f64;
    let mut h = 0.0f64;
    for &c in counts.values() {
        let p = c as f64 / total;
        h -= p * p.log2();
    }
    h
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-6;

    // ── Victor-Purpura ──────────────────────────────────────────────

    #[test]
    fn vp_identical() {
        let times = vec![0.1, 0.3, 0.5, 0.7, 0.9];
        let d = victor_purpura_distance(&times, &times, 1000.0);
        assert!(d < EPS, "identical trains should have VP=0, got {d}");
    }

    #[test]
    fn vp_empty_a() {
        let d = victor_purpura_distance(&[], &[0.1, 0.2, 0.3], 1000.0);
        assert!((d - 3.0).abs() < EPS);
    }

    #[test]
    fn vp_empty_b() {
        let d = victor_purpura_distance(&[0.1, 0.2], &[], 1000.0);
        assert!((d - 2.0).abs() < EPS);
    }

    #[test]
    fn vp_both_empty() {
        let d = victor_purpura_distance(&[], &[], 1000.0);
        assert!(d < EPS);
    }

    #[test]
    fn vp_symmetric() {
        let a = vec![0.1, 0.3, 0.5];
        let b = vec![0.15, 0.35, 0.55, 0.75];
        let d1 = victor_purpura_distance(&a, &b, 500.0);
        let d2 = victor_purpura_distance(&b, &a, 500.0);
        assert!(
            (d1 - d2).abs() < EPS,
            "VP should be symmetric: {d1} vs {d2}"
        );
    }

    #[test]
    fn vp_single_spikes_close() {
        let d = victor_purpura_distance(&[0.1], &[0.1001], 1000.0);
        assert!(
            d < 1.0,
            "close spikes should cost less than insert+delete, got {d}"
        );
    }

    // ── Van Rossum ──────────────────────────────────────────────────

    /// The part after the last step counts, so it does not matter when the spike comes.
    #[test]
    fn van_rossum_distance_of_one_spike_more() {
        for step in [0, 150, 299] {
            let mut train = vec![0.0; 300];
            train[step] = 1.0;
            let d = van_rossum_distance(&train, &[0.0; 300], 0.001, 10.0);
            assert!((d - 0.5_f64.sqrt()).abs() < 1e-12, "spike at {step}: {d}");
        }
    }

    /// Two spikes 5 ms apart: the square is `1 - exp(-5/10)`.
    #[test]
    fn van_rossum_distance_of_a_shift() {
        let (mut a, mut b) = (vec![0.0; 300], vec![0.0; 300]);
        (a[100], b[105]) = (1.0, 1.0);
        let d = van_rossum_distance(&a, &b, 0.001, 10.0);
        assert!((d * d - (1.0 - (-0.5_f64).exp())).abs() < 1e-12, "{d}");
        assert!(van_rossum_distance(&a, &b, 0.001, 0.0).is_nan());
        assert!(van_rossum_distance(&[], &[], 0.001, 10.0) < 1e-12);
    }

    // ── Earth mover's ───────────────────────────────────────────────

    #[test]
    fn emd_identical() {
        let times = vec![0.1, 0.3, 0.5, 0.7];
        let d = earth_movers_distance(&times, &times, 0.0, 1.0, 100);
        assert!(d < EPS, "identical distributions: EMD should be 0, got {d}");
    }

    // ── Cross-correlation ───────────────────────────────────────────

    #[test]
    fn xcorr_self() {
        let times = vec![0.1, 0.3, 0.5, 0.7, 0.9];
        let hist = cross_correlation(&times, &times, 0.01, 0.05);
        let peak = hist.iter().cloned().fold(0.0f64, f64::max);
        assert!(
            peak >= 5.0,
            "self-correlation should have peak=N, got {peak}"
        );
    }

    // ── Event synchronization ───────────────────────────────────────

    #[test]
    fn event_sync_identical() {
        let times = vec![0.1, 0.3, 0.5];
        let s = event_synchronization(&times, &times, 0.01);
        assert!(s > 0.0, "identical: event sync should be > 0");
    }

    // ── STTC ────────────────────────────────────────────────────────

    #[test]
    fn sttc_identical() {
        let times = vec![0.1, 0.3, 0.5, 0.7, 0.9];
        let s = spike_time_tiling_coefficient(&times, &times, 0.01, 0.0, 1.0);
        assert!(s > 0.5, "identical: STTC should be high, got {s}");
    }

    // ── Coincidence index ───────────────────────────────────────────

    #[test]
    fn coincidence_identical() {
        let times = vec![0.1, 0.3, 0.5];
        let c = coincidence_index(&times, &times, 0.01);
        assert!(
            (c - 1.0).abs() < EPS,
            "identical: CI should be 1.0, got {c}"
        );
    }

    // ── Multi-neuron VP ─────────────────────────────────────────────

    #[test]
    fn multi_vp_diagonal_zero() {
        let trains = vec![
            vec![0.1, 0.3, 0.5],
            vec![0.15, 0.35, 0.55],
            vec![0.2, 0.4, 0.6],
        ];
        let mat = multi_neuron_victor_purpura(&trains, 1000.0);
        for i in 0..3 {
            assert!(mat[i * 3 + i] < EPS, "diagonal should be 0");
        }
    }

    #[test]
    fn multi_vp_symmetric() {
        let trains = vec![vec![0.1, 0.3, 0.5], vec![0.15, 0.35, 0.55]];
        let mat = multi_neuron_victor_purpura(&trains, 1000.0);
        assert!((mat[1] - mat[2]).abs() < EPS);
    }

    // ── Lempel-Ziv ──────────────────────────────────────────────────

    /// The parsings of two sequences printed in doi:10.1186/1743-0003-8-13, six words each.
    #[test]
    fn lempel_ziv_counts_the_words_of_the_published_examples() {
        for text in ["0001101001000101", "1011110100010"] {
            let train: Vec<u8> = text.bytes().map(|c| c - b'0').collect();
            let n = train.len() as f64;
            let wanted = 6.0 / (n / n.log2());
            assert!((lempel_ziv_complexity(&train) - wanted).abs() < 1e-12);
        }
    }

    /// `1` and then a copy of it to the end: two words. `0`, `1` and a copy: three.
    #[test]
    fn lempel_ziv_of_regular_trains() {
        let limit = 100.0 / 100.0_f64.log2();
        assert!((lempel_ziv_complexity(&[1; 100]) * limit - 2.0).abs() < 1e-12);
        let alternating: Vec<u8> = (0..100).map(|i| i % 2).collect();
        assert!((lempel_ziv_complexity(&alternating) * limit - 3.0).abs() < 1e-12);
        assert_eq!(lempel_ziv_complexity(&[]), 0.0);
        assert_eq!(lempel_ziv_complexity(&[1]), 1.0);
    }

    // ── Approximate entropy ─────────────────────────────────────────

    #[test]
    fn apen_regular() {
        let data: Vec<f64> = (0..200).map(|i| (i as f64 * 0.1).sin()).collect();
        let ae = approximate_entropy(&data, 2, 0.2);
        assert!(!ae.is_nan(), "ApEn should be computable");
        assert!(ae >= 0.0, "ApEn should be non-negative, got {ae}");
    }

    #[test]
    fn apen_short() {
        assert!(approximate_entropy(&[1.0, 2.0], 2, 0.2).is_nan());
    }

    // ── Sample entropy ──────────────────────────────────────────────

    /// 0 1 0 1 0 1 has 2 pairs of matching stretches, and both go on alike. In 0 0 1 0 0 0 the
    /// stretch 0 0 comes at steps 0 and 3 and goes on with 1 and 0.
    #[test]
    fn sample_entropy_of_short_series_by_hand() {
        assert_eq!(sample_entropy(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0], 2, 0.1), 0.0);
        let parting = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(sample_entropy(&parting, 2, 0.1), f64::INFINITY);
        assert!(sample_entropy(&[0.0, 1.0, 2.0, 3.0], 2, 0.1).is_nan());
        assert!(sample_entropy(&[0.0, 1.0, 0.0], 2, 0.1).is_nan());
        assert!(sample_entropy(&parting, usize::MAX, 0.1).is_nan());
    }

    /// With `m = 1` in 0 0 0 1 0 0: six pairs of the four zeros that have a next step, three of
    /// them with the same next step.
    #[test]
    fn sample_entropy_counts_both_lengths_over_the_same_stretches() {
        let entropy = sample_entropy(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 1, 0.1);
        assert!((entropy - 2.0_f64.ln()).abs() < 1e-12, "{entropy}");
    }

    // ── Permutation entropy ─────────────────────────────────────────

    #[test]
    fn perm_ent_monotonic() {
        let data: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let pe = permutation_entropy(&data, 3, 1);
        assert!(pe < 0.1, "monotonic should have low perm entropy, got {pe}");
    }

    #[test]
    fn perm_ent_short() {
        assert!(permutation_entropy(&[1.0, 2.0], 3, 1).is_nan());
    }

    // ── Mutual information from neighbours ───────────────────────────

    /// Four points with k = 1. The nearest neighbours are at 2, 2, 4 and 8, each time in y, so no
    /// other point is strictly closer in y. In x there are 2, 2, 3 and 3 of them, and the estimate
    /// is `H_0 + H_3 - (H_2 + H_2 + H_3 + H_3) / 4` with `H_2 = 3/2` and `H_3 = 11/6`.
    #[test]
    fn mutual_information_of_four_points_by_hand() {
        let (x, y) = ([0.0, 1.0, 1.5, 3.5], [0.0, 2.0, 6.0, 14.0]);
        assert!((kozachenko_leonenko_mi(&x, &y, 1) - 1.0 / 6.0).abs() < 1e-12);
    }

    /// The longer sample counts only up to the length of the other. Two copies share the ranks, so
    /// all four counts are 0 and `H_0 + H_3` is left.
    #[test]
    fn mutual_information_of_a_copy() {
        let (x, y) = ([0.0, 1.0, 3.0, 7.0], [0.0, 1.0, 3.0, 7.0, 100.0]);
        assert!((kozachenko_leonenko_mi(&x, &y, 1) - 11.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn mutual_information_refuses_what_it_cannot_estimate() {
        let xs = [1.0, 2.0, 3.0, 4.0];
        for (x, k) in [
            (xs, 0),
            (xs, 4),
            (xs, usize::MAX),
            ([f64::NAN, 1.0, 2.0, 3.0], 1),
            ([f64::INFINITY, 1.0, 2.0, 3.0], 1),
        ] {
            assert!(kozachenko_leonenko_mi(&x, &xs, k).is_nan());
            assert!(kozachenko_leonenko_mi(&xs, &x, k).is_nan());
        }
        let repeated = [1.0, 1.0, 2.0, 3.0];
        assert!(kozachenko_leonenko_mi(&repeated, &repeated, 1).is_nan());
    }

    // ── Spike train entropy ─────────────────────────────────────────

    #[test]
    fn ste_constant() {
        let train = vec![0u8; 100];
        let h = spike_train_entropy(&train, 4);
        assert!(h < 1e-10, "constant train should have 0 entropy, got {h}");
    }

    #[test]
    fn ste_alternating() {
        let train: Vec<u8> = (0..100).map(|i| (i % 2) as u8).collect();
        let h = spike_train_entropy(&train, 4);
        assert!(h > 0.0, "alternating should have positive entropy");
    }

    #[test]
    fn ste_short() {
        assert!(spike_train_entropy(&[0, 1], 4).is_nan());
    }

    #[test]
    fn permutation_entropy_handles_invalid_params_nan_and_large_order() {
        let data: Vec<f64> = (0..30).map(|i| ((i * 7) % 13) as f64).collect();
        assert!(permutation_entropy(&data, 0, 1).is_nan());
        assert_eq!(permutation_entropy(&data, 1, 1), 0.0);
        assert_eq!(permutation_entropy(&data, 1, 30), 0.0);
        assert!(permutation_entropy(&data, 1, 31).is_nan());
        assert!(permutation_entropy(&data, 3, 0).is_nan());
        assert!(permutation_entropy(&[0.0, f64::NAN, 1.0, 2.0, 3.0], 3, 1).is_nan());
        // order = 21 exceeds 21! > u64::MAX and previously overflowed usize factorial.
        let h21 = permutation_entropy(&data, 21, 1);
        assert!(h21.is_finite() && (0.0..=1.0).contains(&h21), "h21={h21}");
    }

    #[test]
    fn earth_movers_distance_of_one_bin() {
        // One of two spikes moves by one bin of 1 s, and a train on its own has the full weight.
        let d = earth_movers_distance(&[0.5, 1.5], &[0.5, 2.5], 0.0, 4.0, 4);
        assert!((d - 0.5).abs() < EPS, "got {d}");
        assert_eq!(earth_movers_distance(&[0.5], &[0.5], 0.0, 4.0, 0), 0.0);
        // Spikes behind the end of the recording fall into no bin.
        assert_eq!(earth_movers_distance(&[9.0], &[9.0], 0.0, 4.0, 4), 0.0);
        assert_eq!(earth_movers_distance(&[0.5, 9.0], &[0.5], 0.0, 4.0, 4), 0.0);
    }

    #[test]
    fn trains_without_spikes_have_no_common_events() {
        let one = [0.5];
        assert_eq!(event_synchronization(&[], &one, 0.01), 0.0);
        assert_eq!(event_synchronization(&one, &[], 0.01), 0.0);
        assert_eq!(
            spike_time_tiling_coefficient(&[], &one, 0.01, 0.0, 1.0),
            0.0
        );
        assert_eq!(
            spike_time_tiling_coefficient(&one, &one, 0.01, 1.0, 1.0),
            0.0
        );
        assert_eq!(coincidence_index(&[], &one, 0.01), 0.0);
    }

    #[test]
    fn tiling_windows_over_the_whole_recording_say_nothing() {
        // Both windows of 2 s cover the recording of 1 s, and the ratio has no denominator.
        let c = spike_time_tiling_coefficient(&[0.5], &[0.5], 1.0, 0.0, 1.0);
        assert_eq!(c, 0.0);
    }

    #[test]
    fn permutation_entropy_refuses_an_overflowing_delay() {
        let data = [0.1, 0.2, 0.3];
        assert!(permutation_entropy(&data, usize::MAX, 2).is_nan());
        assert!(permutation_entropy(&data, 3, usize::MAX / 2).is_nan());
    }

    #[test]
    fn spike_train_entropy_rejects_invalid_word_lengths() {
        let bits = [1u8, 0, 1, 1, 0, 1];
        assert!(spike_train_entropy(&bits, 0).is_nan());
        assert!(spike_train_entropy(&bits, 65).is_nan());
    }
}

// ---------------------------------------------------------------------------
// PyO3 bindings
// ---------------------------------------------------------------------------

#[cfg(feature = "pyo3_bindings")]
mod python {
    use super::*;
    use numpy::{PyArray1, PyReadonlyArray1};
    use pyo3::prelude::*;

    #[pyfunction]
    fn py_van_rossum_distance<'py>(
        train_a: PyReadonlyArray1<'py, f64>,
        train_b: PyReadonlyArray1<'py, f64>,
        dt: f64,
        tau_ms: f64,
    ) -> PyResult<f64> {
        Ok(van_rossum_distance(
            train_a.as_slice()?,
            train_b.as_slice()?,
            dt,
            tau_ms,
        ))
    }

    #[pyfunction]
    fn py_victor_purpura_distance<'py>(
        times_a: PyReadonlyArray1<'py, f64>,
        times_b: PyReadonlyArray1<'py, f64>,
        cost_per_s: f64,
    ) -> PyResult<f64> {
        Ok(victor_purpura_distance(
            times_a.as_slice()?,
            times_b.as_slice()?,
            cost_per_s,
        ))
    }

    #[pyfunction]
    fn py_multi_neuron_vp<'py>(
        py: Python<'py>,
        spike_times_list: Vec<PyReadonlyArray1<'py, f64>>,
        cost_per_s: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let trains: Vec<Vec<f64>> = spike_times_list
            .iter()
            .map(|a| Ok(a.as_slice()?.to_vec()))
            .collect::<PyResult<Vec<_>>>()?;
        let mat = multi_neuron_victor_purpura(&trains, cost_per_s);
        Ok(PyArray1::from_vec(py, mat))
    }

    #[pyfunction]
    fn py_isi_distance<'py>(
        train_a: PyReadonlyArray1<'py, f64>,
        train_b: PyReadonlyArray1<'py, f64>,
        dt: f64,
    ) -> PyResult<f64> {
        Ok(isi_distance(train_a.as_slice()?, train_b.as_slice()?, dt))
    }

    #[pyfunction]
    fn py_spike_distance<'py>(
        times_a: PyReadonlyArray1<'py, f64>,
        times_b: PyReadonlyArray1<'py, f64>,
        t_start: f64,
        t_end: f64,
    ) -> PyResult<f64> {
        Ok(spike_distance(
            times_a.as_slice()?,
            times_b.as_slice()?,
            t_start,
            t_end,
        ))
    }

    #[pyfunction]
    fn py_spike_sync<'py>(
        times_a: PyReadonlyArray1<'py, f64>,
        times_b: PyReadonlyArray1<'py, f64>,
        t_start: f64,
        t_end: f64,
    ) -> PyResult<f64> {
        Ok(spike_sync(
            times_a.as_slice()?,
            times_b.as_slice()?,
            t_start,
            t_end,
        ))
    }

    #[pyfunction]
    fn py_hunter_milton<'py>(
        times_a: PyReadonlyArray1<'py, f64>,
        times_b: PyReadonlyArray1<'py, f64>,
        tau: f64,
    ) -> PyResult<f64> {
        Ok(hunter_milton_similarity(
            times_a.as_slice()?,
            times_b.as_slice()?,
            tau,
        ))
    }

    #[pyfunction]
    fn py_earth_movers_distance<'py>(
        times_a: PyReadonlyArray1<'py, f64>,
        times_b: PyReadonlyArray1<'py, f64>,
        t_start: f64,
        t_end: f64,
        n_bins: usize,
    ) -> PyResult<f64> {
        Ok(earth_movers_distance(
            times_a.as_slice()?,
            times_b.as_slice()?,
            t_start,
            t_end,
            n_bins,
        ))
    }

    #[pyfunction]
    fn py_cross_correlation<'py>(
        py: Python<'py>,
        times_a: PyReadonlyArray1<'py, f64>,
        times_b: PyReadonlyArray1<'py, f64>,
        bin_size: f64,
        max_lag: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let hist = cross_correlation(times_a.as_slice()?, times_b.as_slice()?, bin_size, max_lag);
        Ok(PyArray1::from_vec(py, hist))
    }

    #[pyfunction]
    fn py_event_synchronization<'py>(
        times_a: PyReadonlyArray1<'py, f64>,
        times_b: PyReadonlyArray1<'py, f64>,
        tau: f64,
    ) -> PyResult<f64> {
        Ok(event_synchronization(
            times_a.as_slice()?,
            times_b.as_slice()?,
            tau,
        ))
    }

    #[pyfunction]
    fn py_sttc<'py>(
        times_a: PyReadonlyArray1<'py, f64>,
        times_b: PyReadonlyArray1<'py, f64>,
        dt: f64,
        t_start: f64,
        t_end: f64,
    ) -> PyResult<f64> {
        Ok(spike_time_tiling_coefficient(
            times_a.as_slice()?,
            times_b.as_slice()?,
            dt,
            t_start,
            t_end,
        ))
    }

    #[pyfunction]
    fn py_coincidence_index<'py>(
        times_a: PyReadonlyArray1<'py, f64>,
        times_b: PyReadonlyArray1<'py, f64>,
        window: f64,
    ) -> PyResult<f64> {
        Ok(coincidence_index(
            times_a.as_slice()?,
            times_b.as_slice()?,
            window,
        ))
    }

    #[pyfunction]
    fn py_lempel_ziv_complexity<'py>(data: PyReadonlyArray1<'py, u8>) -> PyResult<f64> {
        Ok(lempel_ziv_complexity(data.as_slice()?))
    }

    #[pyfunction]
    fn py_approximate_entropy<'py>(
        data: PyReadonlyArray1<'py, f64>,
        m: usize,
        r: f64,
    ) -> PyResult<f64> {
        Ok(approximate_entropy(data.as_slice()?, m, r))
    }

    #[pyfunction]
    fn py_sample_entropy<'py>(data: PyReadonlyArray1<'py, f64>, m: usize, r: f64) -> PyResult<f64> {
        Ok(sample_entropy(data.as_slice()?, m, r))
    }

    #[pyfunction]
    fn py_permutation_entropy<'py>(
        data: PyReadonlyArray1<'py, f64>,
        order: usize,
        delay: usize,
    ) -> PyResult<f64> {
        Ok(permutation_entropy(data.as_slice()?, order, delay))
    }

    #[pyfunction]
    fn py_kozachenko_leonenko_mi<'py>(
        x: PyReadonlyArray1<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        k: usize,
    ) -> PyResult<f64> {
        Ok(kozachenko_leonenko_mi(x.as_slice()?, y.as_slice()?, k))
    }

    #[pyfunction]
    fn py_spike_train_entropy<'py>(
        binned: PyReadonlyArray1<'py, u8>,
        word_length: usize,
    ) -> PyResult<f64> {
        Ok(spike_train_entropy(binned.as_slice()?, word_length))
    }

    #[pymodule]
    fn spike_stats_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(py_van_rossum_distance, m)?)?;
        m.add_function(wrap_pyfunction!(py_victor_purpura_distance, m)?)?;
        m.add_function(wrap_pyfunction!(py_multi_neuron_vp, m)?)?;
        m.add_function(wrap_pyfunction!(py_isi_distance, m)?)?;
        m.add_function(wrap_pyfunction!(py_spike_distance, m)?)?;
        m.add_function(wrap_pyfunction!(py_spike_sync, m)?)?;
        m.add_function(wrap_pyfunction!(py_hunter_milton, m)?)?;
        m.add_function(wrap_pyfunction!(py_earth_movers_distance, m)?)?;
        m.add_function(wrap_pyfunction!(py_cross_correlation, m)?)?;
        m.add_function(wrap_pyfunction!(py_event_synchronization, m)?)?;
        m.add_function(wrap_pyfunction!(py_sttc, m)?)?;
        m.add_function(wrap_pyfunction!(py_coincidence_index, m)?)?;
        m.add_function(wrap_pyfunction!(py_lempel_ziv_complexity, m)?)?;
        m.add_function(wrap_pyfunction!(py_approximate_entropy, m)?)?;
        m.add_function(wrap_pyfunction!(py_sample_entropy, m)?)?;
        m.add_function(wrap_pyfunction!(py_permutation_entropy, m)?)?;
        m.add_function(wrap_pyfunction!(py_kozachenko_leonenko_mi, m)?)?;
        m.add_function(wrap_pyfunction!(py_spike_train_entropy, m)?)?;
        Ok(())
    }
}
