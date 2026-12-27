// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike-triggered analysis and receptive field estimation

/// The first steps of the windows before those spikes that have a whole window before them.
fn window_starts(
    stimulus: &[f64],
    binary_train: &[i32],
    window_steps: i64,
) -> Result<(Vec<usize>, usize), String> {
    let window = usize::try_from(window_steps).unwrap_or(0);
    if window == 0 {
        return Err(format!(
            "window_steps must be at least 1, got {window_steps}"
        ));
    }
    let steps = stimulus.len().min(binary_train.len());
    let spikes = (window..steps).filter(|&step| binary_train[step] > 0);
    Ok((spikes.map(|step| step - window).collect(), window))
}

/// Average of the stimulus in the windows that begin at `starts`.
fn mean_window(stimulus: &[f64], starts: &[usize], window: usize) -> Vec<f64> {
    let mut mean = vec![0.0; window];
    for &start in starts {
        for (sum, value) in mean.iter_mut().zip(&stimulus[start..start + window]) {
            *sum += value;
        }
    }
    mean.iter().map(|sum| sum / starts.len() as f64).collect()
}

/// Average the stimulus before the spikes (STA).
///
/// The result holds `window_steps` averages; the last belongs to the step before the spike. A
/// spike with fewer steps before it does not count, and without any other all values are NaN.
/// A window below one step is refused.
pub fn spike_triggered_average(
    stimulus: &[f64],
    binary_train: &[i32],
    window_steps: i64,
) -> Result<Vec<f64>, String> {
    let (starts, window) = window_starts(stimulus, binary_train, window_steps)?;
    Ok(mean_window(stimulus, &starts, window))
}

/// Compute the covariance of the stimulus before the spikes (STC).
///
/// The sum of the products without the average over the number of spikes minus 1 (Schwartz,
/// Pillow, Rust & Simoncelli 2006, doi:10.1167/6.4.13), as a symmetric matrix row by row. NaN for
/// fewer than two spikes with a whole window before them. A window below one step is refused,
/// and so is one whose matrix does not fit into memory.
pub fn spike_triggered_covariance(
    stimulus: &[f64],
    binary_train: &[i32],
    window_steps: i64,
) -> Result<Vec<f64>, String> {
    let (starts, window) = window_starts(stimulus, binary_train, window_steps)?;
    let mut covariance = Vec::new();
    let size = window.saturating_mul(window);
    covariance
        .try_reserve_exact(size)
        .map_err(|_| format!("a matrix with {window} rows does not fit into memory"))?;
    if starts.len() < 2 {
        covariance.resize(size, f64::NAN);
        return Ok(covariance);
    }
    covariance.resize(size, 0.0);
    let mean = mean_window(stimulus, &starts, window);
    for &start in &starts {
        let samples = &stimulus[start..start + window];
        let centred: Vec<f64> = samples.iter().zip(&mean).map(|(x, m)| x - m).collect();
        for (row, a) in covariance.chunks_exact_mut(window).zip(&centred) {
            for (sum, b) in row.iter_mut().zip(&centred) {
                *sum += a * b;
            }
        }
    }
    let freedom = (starts.len() - 1) as f64;
    covariance.iter_mut().for_each(|sum| *sum /= freedom);
    Ok(covariance)
}

/// Equal bins between the lowest and the highest value.
#[derive(Default)]
struct Bins {
    edges: Vec<f64>,
    visits: Vec<usize>,
    /// Rate (Hz) in each bin, NaN where no step falls into it.
    rates: Vec<f64>,
}

impl Bins {
    /// The share of the steps and the rate of each visited bin.
    fn visited(&self) -> Vec<(f64, f64)> {
        let total = self.visits.iter().sum::<usize>() as f64;
        let bins = self.visits.iter().zip(&self.rates);
        let visited = bins.filter(|(&visits, _)| visits > 0);
        visited
            .map(|(&visits, &rate)| (visits as f64 / total, rate))
            .collect()
    }
}

/// Sort the steps by a value and return the rate in each bin; no bins without a finite value.
fn rates_by_value(
    binary_train: &[i32],
    values: &[f64],
    n_bins: i64,
    dt: f64,
) -> Result<Bins, String> {
    let bins = usize::try_from(n_bins).unwrap_or(0);
    if bins == 0 {
        return Err(format!("n_bins must be at least 1, got {n_bins}"));
    }
    if !(dt > 0.0 && dt.is_finite()) {
        return Err(format!("dt must be above 0 and finite, got {dt}"));
    }
    let steps = binary_train.iter().zip(values);
    let known: Vec<(f64, f64)> = steps
        .filter(|(_, value)| value.is_finite())
        .map(|(&spikes, &value)| (value, f64::from(spikes)))
        .collect();
    if known.is_empty() {
        return Ok(Bins::default());
    }
    let low = known.iter().map(|k| k.0).fold(f64::INFINITY, f64::min);
    let high = known.iter().map(|k| k.0).fold(f64::NEG_INFINITY, f64::max);
    let width = (high - low) / bins as f64;
    let mut visits = vec![0_usize; bins];
    let mut counts = vec![0.0; bins];
    for (value, spikes) in known {
        let bin = if width > 0.0 {
            (((value - low) / width) as usize).min(bins - 1)
        } else {
            0
        };
        visits[bin] += 1;
        counts[bin] += spikes;
    }
    let rate = |(&visits, count): (&usize, &f64)| match visits {
        0 => f64::NAN,
        _ => count / (visits as f64 * dt),
    };
    Ok(Bins {
        rates: visits.iter().zip(&counts).map(rate).collect(),
        edges: (0..=bins).map(|k| low + width * k as f64).collect(),
        visits,
    })
}

/// Compute how many bits a spike tells about the position (Skaggs et al. 1993).
///
/// `sum(p_i * r_i / r * log2(r_i / r))` over the bins, with the share `p_i` of the steps in a bin,
/// the rate `r_i` there and the mean rate `r`. Steps without a finite position are left out. NaN
/// without a spike. No bins and a `dt` (s) that is not a finite number above 0 are refused.
pub fn spatial_information(
    binary_train: &[i32],
    positions: &[f64],
    n_bins: i64,
    dt: f64,
) -> Result<f64, String> {
    let visited = rates_by_value(binary_train, positions, n_bins, dt)?.visited();
    let mean_rate: f64 = visited.iter().map(|(share, rate)| share * rate).sum();
    if mean_rate <= 0.0 {
        return Ok(f64::NAN);
    }
    let firing = visited.iter().filter(|(_, rate)| *rate > 0.0);
    let bits: f64 = firing
        .map(|(share, rate)| share * rate / mean_rate * (rate / mean_rate).log2())
        .sum();
    Ok(bits.max(0.0))
}

/// Find the stretches of a track where a neuron fires more than elsewhere.
///
/// A field is a run of neighbouring bins whose rate exceeds the mean rate of the visited bins by
/// more than `threshold_std` standard deviations; place cells were found by O'Keefe & Dostrovsky
/// 1971, the rule is one of this library. Returns the start and the end of each field. A bin that
/// was never visited ends one. Refuses what [`spatial_information`] refuses.
pub fn place_field_detection(
    binary_train: &[i32],
    positions: &[f64],
    n_bins: i64,
    threshold_std: f64,
    dt: f64,
) -> Result<Vec<(f64, f64)>, String> {
    let bins = rates_by_value(binary_train, positions, n_bins, dt)?;
    let rates: Vec<f64> = bins.visited().iter().map(|&(_, rate)| rate).collect();
    let count = rates.len() as f64;
    let mean = rates.iter().sum::<f64>() / count;
    let variance = rates.iter().map(|rate| (rate - mean).powi(2)).sum::<f64>() / count;
    let threshold = mean + threshold_std * variance.sqrt();

    let mut fields = Vec::new();
    let mut start = None;
    for (rate, edge) in bins.rates.iter().zip(&bins.edges) {
        if *rate > threshold {
            start = start.or(Some(*edge));
        } else if let Some(begin) = start.take() {
            fields.push((begin, *edge));
        }
    }
    if let (Some(begin), Some(end)) = (start, bins.edges.last()) {
        fields.push((begin, *end));
    }
    Ok(fields)
}

/// Compute the mean firing rate for each stimulus value (Dayan & Abbott 2001).
///
/// Returns the rate (Hz) in each bin, NaN where no step falls into it, and the centres of the
/// bins; both are empty without a finite value. Steps without one are left out. Refuses what
/// [`spatial_information`] refuses.
pub fn tuning_curve(
    binary_train: &[i32],
    stimulus_values: &[f64],
    n_bins: i64,
    dt: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let bins = rates_by_value(binary_train, stimulus_values, n_bins, dt)?;
    let centres = bins.edges.windows(2).map(|e| (e[0] + e[1]) / 2.0).collect();
    Ok((bins.rates, centres))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRAIN: [i32; 8] = [1, 0, 0, 1, 0, 1, 0, 1];
    const RAMP: [f64; 8] = [0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0];

    #[test]
    fn the_average_ends_before_the_spike() {
        let average = spike_triggered_average(&RAMP, &TRAIN, 2).unwrap();
        assert_eq!(
            average,
            vec![(1.0 + 9.0 + 25.0) / 3.0, (4.0 + 16.0 + 36.0) / 3.0]
        );
    }

    #[test]
    fn the_covariance_is_that_of_the_windows() {
        let covariance = spike_triggered_covariance(&RAMP, &TRAIN, 2).unwrap();
        let expected = [
            448.0 / 3.0,
            200.0 - 8.0 / 3.0,
            200.0 - 8.0 / 3.0,
            784.0 / 3.0,
        ];
        for (got, want) in covariance.iter().zip(expected) {
            assert!((got - want).abs() < 1e-9, "{got} is not {want}");
        }
    }

    #[test]
    fn too_few_spikes_have_no_average_and_no_covariance() {
        let silent = spike_triggered_average(&RAMP, &[0; 8], 3).unwrap();
        assert!(silent.len() == 3 && silent.iter().all(|value| value.is_nan()));
        let single = spike_triggered_covariance(&RAMP, &TRAIN, 6).unwrap();
        assert!(single.len() == 36 && single.iter().all(|value| value.is_nan()));
    }

    #[test]
    fn a_window_without_steps_or_beyond_memory_is_refused() {
        assert!(spike_triggered_average(&RAMP, &TRAIN, 0).is_err());
        assert!(spike_triggered_covariance(&RAMP, &TRAIN, -1).is_err());
        assert!(spike_triggered_covariance(&RAMP, &TRAIN, 1 << 40).is_err());
    }

    #[test]
    fn a_spike_in_one_of_four_places_tells_two_bits() {
        let positions = [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0];
        let one = spatial_information(&[0, 1, 0, 0, 0, 1, 0, 0], &positions, 4, 0.001).unwrap();
        let all = spatial_information(&[1; 8], &positions, 4, 0.001).unwrap();
        assert!((one - 2.0).abs() < 1e-12 && all == 0.0);
        let silent = spatial_information(&[0; 8], &positions, 4, 0.001).unwrap();
        assert!(silent.is_nan());
    }

    #[test]
    fn a_place_never_visited_is_no_silent_place() {
        let positions = [0.0, 0.5, 9.5, 10.0, f64::NAN];
        let train = [1, 1, 1, 1, 0];
        assert!(place_field_detection(&train, &positions, 10, 2.0, 0.001)
            .unwrap()
            .is_empty());
        let (rates, centres) = tuning_curve(&train, &positions, 10, 0.001).unwrap();
        assert!(rates[0] == 1000.0 && rates[9] == 1000.0);
        assert!(rates[1..9].iter().all(|rate| rate.is_nan()));
        assert_eq!((centres[0], centres[9]), (0.5, 9.5));
    }

    #[test]
    fn fields_end_with_the_rate_the_visits_and_the_track() {
        let positions: Vec<f64> = [0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0].to_vec();
        let train = [0, 1, 1, 1, 1, 0, 1, 1];
        let fields = place_field_detection(&train, &positions, 8, 0.5, 1.0).unwrap();
        assert_eq!(fields, vec![(1.0, 4.0), (5.0, 6.0), (7.0, 8.0)]);
    }

    #[test]
    fn values_without_an_order_or_a_scale_are_answered_or_refused() {
        assert_eq!(
            tuning_curve(&[1, 0], &[7.0, 7.0], 1, 0.5).unwrap(),
            (vec![1.0], vec![7.0])
        );
        let empty = tuning_curve(&[1, 0], &[f64::NAN; 2], 5, 0.001).unwrap();
        assert!(empty.0.is_empty() && empty.1.is_empty());
        assert!(place_field_detection(&[], &[], 5, 2.0, 0.001)
            .unwrap()
            .is_empty());
        assert!(tuning_curve(&[1], &[1.0], 0, 0.001).is_err());
        assert!(spatial_information(&[1], &[1.0], 5, 0.0).is_err());
    }
}
