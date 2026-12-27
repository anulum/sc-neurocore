// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Temporal pattern detection: bursts, latency, onset, change points

use super::basic::{bin_spike_train, spike_times};

/// Find the bursts: runs of spikes with intervals shorter than a limit.
///
/// An interval of just `max_isi_ms` ends a burst, and one of fewer than `min_spikes` spikes is left
/// out. Returns the times of the first and the last spike (s) and the number of spikes of each
/// burst. A step `dt` (s) that is negative or not finite is refused.
pub fn burst_detection(
    binary_train: &[i32],
    dt: f64,
    max_isi_ms: f64,
    min_spikes: usize,
) -> Result<Vec<(f64, f64, usize)>, String> {
    if !dt.is_finite() || dt < 0.0 {
        return Err(format!(
            "dt must be a finite non-negative real number, got {dt:?}"
        ));
    }
    let steps = spike_times(binary_train, 1.0);
    // Differences of whole steps: those of the times can fall on either side of the limit.
    let short: Vec<bool> = steps
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) * dt * 1000.0 < max_isi_ms * (1.0 - 1e-9))
        .collect();
    let mut bursts = Vec::new();
    let mut first = 0;
    for run in short.chunk_by(|a, b| a == b) {
        let last = first + run.len();
        if run[0] && run.len() + 1 >= min_spikes {
            bursts.push((steps[first] * dt, steps[last] * dt, run.len() + 1));
        }
        first = last;
    }
    Ok(bursts)
}

/// Time of the first spike from the start of the train (s); NaN without a spike.
pub fn first_spike_latency(binary_train: &[i32], dt: f64) -> f64 {
    binary_train
        .iter()
        .position(|&value| value > 0)
        .map_or(f64::NAN, |step| step as f64 * dt)
}

/// Time (s) of the first step after a baseline whose value exceeds that of the baseline.
///
/// The first `baseline_steps` steps are the baseline. A step has to exceed their mean by more than
/// `threshold_sigma` standard deviations. NaN without such a step, or when the train ends with the
/// baseline.
pub fn response_onset(
    binary_train: &[i32],
    baseline_steps: usize,
    dt: f64,
    threshold_sigma: f64,
) -> f64 {
    if binary_train.len() <= baseline_steps {
        return f64::NAN;
    }
    let (baseline, later) = binary_train.split_at(baseline_steps);
    let n = baseline_steps as f64;
    let sum: f64 = baseline.iter().map(|&value| f64::from(value)).sum();
    let squares: f64 = baseline.iter().map(|&value| f64::from(value).powi(2)).sum();
    // Both sides are multiplied by the number of steps. These sums are whole numbers, so a value at
    // the limit does not exceed it by rounding, as 1 would after a baseline with a tenth of spikes.
    let deviation = (n * squares - sum * sum).sqrt().max(1e-10 * n);
    later
        .iter()
        .position(|&value| n * f64::from(value) - sum > threshold_sigma * deviation)
        .map_or(f64::NAN, |step| (baseline_steps + step) as f64 * dt)
}

/// Find changes of the firing rate with cumulative sums in both directions (Page 1954).
///
/// The first `baseline_bins` bins of `bin_size` steps give the mean `m` and the standard deviation
/// `s` of the steady spike count. For every later count `x` the sums
/// `max(0, up + x - m - allowance * s)` and `max(0, down + m - allowance * s - x)` are carried on.
/// One above `threshold * s` is a change, dated to the bin in which this sum left 0. The bin of the
/// alarm starts the next baseline (doi:10.1093/biomet/41.1-2.100; tabular form of the NIST/SEMATECH
/// e-Handbook, section 6.3.2.3).
///
/// Returns the first bin of each new rate, in increasing order. After a baseline without any spread
/// every other count is a change. An empty bin, a baseline of fewer than two bins and one that no
/// bin follows are refused.
pub fn change_point_detection(
    binary_train: &[i32],
    bin_size: usize,
    threshold: f64,
    allowance: f64,
    baseline_bins: usize,
) -> Result<Vec<usize>, String> {
    if bin_size == 0 {
        return Err("bin_size must be a positive integer, got 0".to_string());
    }
    let counts: Vec<f64> = bin_spike_train(binary_train, bin_size)
        .iter()
        .map(|&count| count as f64)
        .collect();
    if baseline_bins < 2 || counts.len() <= baseline_bins {
        return Err(format!(
            "baseline_bins must be at least 2 and below the {} bins of the train, got {}",
            counts.len(),
            baseline_bins
        ));
    }
    let mut changes = Vec::new();
    let mut start = 0;
    while let Some((change, alarm)) =
        next_change(&counts, start, threshold, allowance, baseline_bins)
    {
        changes.push(change);
        start = alarm;
    }
    Ok(changes)
}

/// The first bin of the next new rate and the bin of its alarm, with a baseline from `start` on.
fn next_change(
    counts: &[f64],
    start: usize,
    threshold: f64,
    allowance: f64,
    baseline_bins: usize,
) -> Option<(usize, usize)> {
    let watched = start + baseline_bins;
    let baseline = counts.get(start..watched)?;
    let mean = baseline.iter().sum::<f64>() / baseline_bins as f64;
    let squares: f64 = baseline.iter().map(|count| (count - mean).powi(2)).sum();
    let deviation = (squares / (baseline_bins - 1) as f64).sqrt();
    let (mut up, mut down) = (0.0_f64, 0.0_f64);
    let (mut up_from, mut down_from) = (watched, watched);
    for (i, &count) in counts.iter().enumerate().skip(watched) {
        up = (up + count - mean - allowance * deviation).max(0.0);
        down = (down + mean - allowance * deviation - count).max(0.0);
        if up == 0.0 {
            up_from = i + 1;
        }
        if down == 0.0 {
            down_from = i + 1;
        }
        if up.max(down) > threshold * deviation {
            return Some((if up > down { up_from } else { down_from }, i));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A train of `len` steps with a spike at each of the given ones.
    fn make_train(spikes: &[usize], len: usize) -> Vec<i32> {
        let mut train = vec![0; len];
        for &step in spikes {
            train[step] = 1;
        }
        train
    }

    /// A train with the given number of spikes in each bin.
    fn binned(counts: &[usize], bin_size: usize) -> Vec<i32> {
        counts
            .iter()
            .flat_map(|&count| (0..bin_size).map(move |step| i32::from(step < count)))
            .collect()
    }

    #[test]
    fn a_run_of_too_few_spikes_is_no_burst() {
        // Two pairs of spikes are left out, and the run of three between them is found.
        let train = make_train(&[10, 12, 90, 92, 94, 170, 172], 200);
        let bursts = burst_detection(&train, 0.001, 5.0, 3).unwrap();
        assert_eq!(bursts, [(90.0 * 0.001, 94.0 * 0.001, 3)]);
        assert_eq!(burst_detection(&train, 0.001, 5.0, 2).unwrap().len(), 3);
        assert_eq!(burst_detection(&train, 0.001, 5.0, 4), Ok(vec![]));
    }

    #[test]
    fn an_interval_of_the_limit_is_in_no_burst() {
        // Intervals as long as the limit make no burst at any time; a longer limit makes one of all.
        for (limit, dt) in [(3, 0.001), (7, 0.001), (11, 1e-4)] {
            let train = make_train(&(0..990).step_by(limit).collect::<Vec<_>>(), 990);
            let limit_ms = limit as f64 * dt * 1000.0;
            assert_eq!(burst_detection(&train, dt, limit_ms, 3), Ok(vec![]));
            let bursts = burst_detection(&train, dt, limit_ms + dt * 1000.0, 3).unwrap();
            assert_eq!(bursts.len(), 1);
            assert_eq!(bursts[0].2, 990_usize.div_ceil(limit));
        }
    }

    #[test]
    fn a_limit_without_an_end_makes_one_burst() {
        let train = make_train(&[0, 40, 90], 100);
        let bursts = burst_detection(&train, 0.5, f64::INFINITY, 3);
        assert_eq!(bursts, Ok(vec![(0.0, 45.0, 3)]));
    }

    #[test]
    fn too_few_spikes_give_no_burst() {
        for spikes in [&[][..], &[10], &[10, 11]] {
            let train = make_train(spikes, 100);
            assert_eq!(burst_detection(&train, 0.001, 10.0, 3), Ok(vec![]));
        }
        assert_eq!(burst_detection(&[1], 0.001, 10.0, 0), Ok(vec![]));
    }

    #[test]
    fn a_burst_needs_a_step_of_time() {
        for (dt, text) in [(-0.5, "-0.5"), (f64::INFINITY, "inf"), (f64::NAN, "NaN")] {
            let message = format!("dt must be a finite non-negative real number, got {text}");
            assert_eq!(burst_detection(&[0, 1], dt, 10.0, 3), Err(message));
        }
    }

    #[test]
    fn the_latency_is_the_time_of_the_first_spike() {
        assert_eq!(first_spike_latency(&make_train(&[42, 50], 100), 0.5), 21.0);
        for silent in [&[][..], &[0; 100], &[-1, 0]] {
            assert!(first_spike_latency(silent, 0.001).is_nan());
        }
    }

    #[test]
    fn the_spread_of_the_baseline_raises_the_limit() {
        // A baseline of 0 and 2 has mean 1 and deviation 1: 4 stays at the limit, 5 exceeds it.
        let mut counts = [0, 2].repeat(10);
        counts.extend([4, 4, 5, 9]);
        assert_eq!(response_onset(&counts, 20, 0.5, 3.0), 11.0);
        assert_eq!(response_onset(&counts, 20, 0.5, 2.0), 10.0);
        assert!(response_onset(&counts, 20, 0.5, 8.0).is_nan());
    }

    #[test]
    fn a_value_at_the_limit_is_no_response() {
        // Ten spikes in a hundred steps: 0.1 + 3 * 0.3 = 1, wherever they are.
        for first in 0..10 {
            for apart in 1..11 {
                let spikes: Vec<_> = (0..10).map(|k| first + k * apart).chain([100]).collect();
                let train = make_train(&spikes, 101);
                assert!(response_onset(&train, 100, 0.001, 3.0).is_nan());
            }
        }
        // With nine of them it is 0.09 + 3 * 0.286 = 0.95.
        let train = make_train(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 150], 200);
        assert_eq!(response_onset(&train, 100, 0.5, 3.0), 75.0);
    }

    #[test]
    fn an_onset_needs_a_baseline_and_a_step_after_it() {
        let train = make_train(&[100], 200);
        assert_eq!(response_onset(&train, 100, 0.5, 3.0), 50.0);
        for (values, baseline_steps) in [(&train[..100], 100), (&train[..0], 0), (&train[..], 0)] {
            assert!(response_onset(values, baseline_steps, 0.5, 3.0).is_nan());
        }
    }

    /// Nine counts with the mean 5 and the sample standard deviation 1.
    const STEADY: [usize; 9] = [4, 6, 4, 6, 4, 6, 4, 6, 5];
    const NONE: [usize; 0] = [];

    fn changes(counts: &[usize], bin_size: usize, allowance: f64) -> Vec<usize> {
        change_point_detection(&binned(counts, bin_size), bin_size, 5.0, allowance, 9).unwrap()
    }

    #[test]
    fn the_published_chart_gives_its_alarm() {
        // NIST/SEMATECH e-Handbook, section 6.3.2.3: means of 20 groups with the target 325 and the
        // standard deviation 0.635. The sum of the rises is 3.01 in group 13, where it left 0, and
        // 4.94 in group 14, where it exceeds 4.1959. A count is 200 per unit above 324.
        let groups = [
            185, 135, 145, 70, 270, 245, 25, 105, 245, 120, 125, 230, 865, 650, 765, 900, 535, 755,
            575, 870,
        ];
        let baseline = [73, 327, 73, 327, 73, 327, 73, 327, 200];
        let found = |groups: &[usize], height: f64| {
            let train = binned(&[&baseline[..], groups].concat(), 1000);
            change_point_detection(&train, 1000, height / 0.635, 0.5, 9).unwrap()
        };
        assert_eq!(found(&groups[..13], 4.1959), NONE);
        assert_eq!(found(&groups[..14], 4.1959), [9 + 12]);
        assert_eq!(found(&groups, 4.1959), [9 + 12]);
        assert_eq!(found(&groups[..13], 3.0), [9 + 12]);
        assert_eq!(found(&groups[..13], 3.02), NONE);
        assert_eq!(found(&groups[..14], 4.95), NONE);
    }

    #[test]
    fn a_shift_of_two_deviations_takes_four_bins() {
        // Each bin adds 2 - 1/2, so the sum is 4.5 after three bins and exceeds 5 with the fourth.
        for level in [3, 7] {
            assert_eq!(changes(&[&STEADY[..], &[level; 3]].concat(), 10, 0.5), NONE);
            assert_eq!(changes(&[&STEADY[..], &[level; 4]].concat(), 10, 0.5), [9]);
        }
    }

    #[test]
    fn the_allowance_holds_small_shifts_back() {
        // A shift of half a deviation adds nothing for 90 bins; without the allowance 11 suffice.
        let counts = [&STEADY.map(|count| 2 * count)[..], &[11; 90]].concat();
        assert_eq!(changes(&counts, 20, 0.5), NONE);
        assert_eq!(changes(&counts, 20, 0.0), [9]);
    }

    #[test]
    fn every_change_is_dated_to_its_first_bin() {
        let counts = [[4, 6].repeat(10), [14, 16].repeat(20), [4, 6].repeat(20)].concat();
        let found = change_point_detection(&binned(&counts, 20), 20, 5.0, 0.5, 20);
        assert_eq!(found, Ok(vec![20, 60]));
    }

    #[test]
    fn after_equal_counts_any_other_count_is_a_change() {
        let regular = [5; 30];
        let found = |later: &[usize]| {
            let train = binned(&[&regular[..], later].concat(), 10);
            change_point_detection(&train, 10, 5.0, 0.5, 20).unwrap()
        };
        assert_eq!(found(&[]), NONE);
        assert_eq!(found(&[6, 5]), [30]);
        assert_eq!(found(&[4, 5]), [30]);
    }

    #[test]
    fn a_baseline_needs_two_bins_and_one_after_it() {
        for (bins, baseline_bins) in [(20, 20), (30, 1), (4, 5)] {
            let found = change_point_detection(&vec![1; 10 * bins], 10, 5.0, 0.5, baseline_bins);
            let message = format!(
                "baseline_bins must be at least 2 and below the {bins} bins of the train, \
                 got {baseline_bins}"
            );
            assert_eq!(found, Err(message));
        }
        let message = "bin_size must be a positive integer, got 0".to_string();
        assert_eq!(
            change_point_detection(&[0, 1], 0, 5.0, 0.5, 20),
            Err(message)
        );
    }
}
