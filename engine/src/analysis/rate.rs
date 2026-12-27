// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Instantaneous and population firing rate estimation

//! Firing rates of spike trains, with the results of the Python module `spike_stats.rate`.

use super::correlation::steps_within;

/// The samples of a kernel and the index of the one at the time of the spike.
fn kernel_samples(kernel: &str, sigma_steps: usize) -> Result<(Vec<f64>, usize), String> {
    let sigma = sigma_steps as f64;
    match kernel {
        "gaussian" => {
            let origin = 3 * sigma_steps;
            let sample = |i: usize| (-0.5 * ((i as f64 - origin as f64) / sigma).powi(2)).exp();
            Ok(((0..=2 * origin).map(sample).collect(), origin))
        }
        "exponential" => {
            let sample = |i: usize| (-(i as f64) / sigma).exp();
            Ok(((0..5 * sigma_steps).map(sample).collect(), 0))
        }
        "rectangular" => Ok((vec![1.0; 2 * sigma_steps + 1], sigma_steps)),
        _ => Err(format!("Unknown kernel: {kernel}")),
    }
}

/// Firing rate (Hz) at every step of a train smoothed with a kernel of area one.
///
/// `"gaussian"` and `"rectangular"` lie symmetrically around a spike. `"exponential"` begins at
/// the spike and decays after it, so its rate depends on past spikes only. `sigma_ms` is the
/// standard deviation, the half width or the time constant; the whole steps in it count, at least
/// one. An unknown kernel, a step that is not above zero and a negative width are refused.
pub fn instantaneous_rate(
    binary_train: &[f64],
    dt: f64,
    kernel: &str,
    sigma_ms: f64,
) -> Result<Vec<f64>, String> {
    let sigma_steps = steps_within(sigma_ms, dt * 1000.0)?.max(1);
    let (mut samples, origin) = kernel_samples(kernel, sigma_steps)?;
    let area = samples.iter().sum::<f64>() * dt;
    samples.iter_mut().for_each(|sample| *sample /= area);

    let n = binary_train.len();
    let rate = |step: usize| {
        // Sample j of the kernel meets the spike at `newest - j`.
        let newest = step + origin;
        let used = (newest + 1).saturating_sub(n)..samples.len().min(newest + 1);
        used.map(|j| samples[j] * binary_train[newest - j]).sum()
    };
    Ok((0..n).map(rate).collect())
}

/// Firing rate (Hz) of a population: the sum of all trains smoothed with a Gaussian.
///
/// The shortest train sets the length. No trains give an empty rate.
pub fn population_rate(trains: &[Vec<f64>], dt: f64, sigma_ms: f64) -> Result<Vec<f64>, String> {
    let Some(min_len) = trains.iter().map(Vec::len).min() else {
        return Ok(vec![]);
    };
    let total: Vec<f64> = (0..min_len)
        .map(|step| trains.iter().map(|train| train[step]).sum())
        .collect();
    instantaneous_rate(&total, dt, "gaussian", sigma_ms)
}

/// Peri-stimulus time histogram: the firing rate in time bins, averaged over trials.
///
/// The whole steps in `bin_ms` make a bin, at least one. Every bin averages the trials that last
/// to its end. Returns the rates (Hz) and the centres of the bins (ms); both follow the width that
/// the bins really have. A step that is not above zero and a negative width are refused.
pub fn psth(trials: &[Vec<f64>], bin_ms: f64, dt: f64) -> Result<(Vec<f64>, Vec<f64>), String> {
    let bin_steps = steps_within(bin_ms, dt * 1000.0)?.max(1);
    let n_bins = trials
        .iter()
        .map(|t| t.len() / bin_steps)
        .max()
        .unwrap_or(0);
    let (mut counts, mut covering) = (vec![0.0_f64; n_bins], vec![0.0_f64; n_bins]);
    for trial in trials {
        for (b, bin) in trial.chunks_exact(bin_steps).enumerate() {
            counts[b] += bin.iter().sum::<f64>();
            covering[b] += 1.0;
        }
    }
    let width = bin_steps as f64 * dt;
    let rates = counts
        .iter()
        .zip(&covering)
        .map(|(count, trials)| count / (trials * width));
    let centres = (0..n_bins).map(|b| (b as f64 + 0.5) * width * 1000.0);
    Ok((rates.collect(), centres.collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: &[f64], wanted: &[f64]) {
        assert_eq!(got.len(), wanted.len());
        for (one, other) in got.iter().zip(wanted) {
            assert!(
                (one - other).abs() <= 1e-9 * other.abs().max(1.0),
                "{one} {other}"
            );
        }
    }

    /// The rate of a single spike in a train of silence.
    fn answer(kernel: &str, spike: usize, steps: usize) -> Vec<f64> {
        let mut train = vec![0.0; steps];
        train[spike] = 1.0;
        instantaneous_rate(&train, 0.001, kernel, 2.0).unwrap()
    }

    #[test]
    fn an_exponential_rate_begins_at_the_spike() {
        let samples: Vec<f64> = (0..10).map(|i| (-f64::from(i) / 2.0).exp()).collect();
        let area = samples.iter().sum::<f64>() * 0.001;
        let mut wanted = vec![0.0; 20];
        for (i, sample) in samples.iter().enumerate() {
            wanted[7 + i] = sample / area;
        }
        close(&answer("exponential", 7, 20), &wanted);
    }

    #[test]
    fn the_other_kernels_lie_around_the_spike() {
        let mut wanted = vec![0.0; 15];
        wanted[5..10].fill(200.0);
        close(&answer("rectangular", 7, 15), &wanted);
        let gaussian = answer("gaussian", 7, 15);
        let mirrored: Vec<f64> = gaussian.iter().rev().copied().collect();
        close(&gaussian, &mirrored);
        close(&[gaussian[9] / gaussian[7]], &[(-0.5_f64).exp()]);
        close(&[gaussian.iter().sum::<f64>()], &[1000.0]);
    }

    #[test]
    fn a_train_shorter_than_the_kernel_keeps_its_length() {
        for kernel in ["gaussian", "exponential", "rectangular"] {
            for steps in [0, 1, 3, 40] {
                let rate = instantaneous_rate(&vec![1.0; steps], 0.001, kernel, 10.0).unwrap();
                assert_eq!(rate.len(), steps);
            }
        }
    }

    #[test]
    fn widths_count_whole_steps() {
        // 0.3 ms at steps of 0.1 ms are three steps to each side, 0.29 ms two.
        let mut train = vec![0.0; 21];
        train[10] = 1.0;
        for (sigma, wide) in [(0.3, 7), (0.29, 5), (0.0, 3)] {
            let rate = instantaneous_rate(&train, 1e-4, "rectangular", sigma).unwrap();
            assert_eq!(rate.iter().filter(|&&value| value > 1.0).count(), wide);
        }
    }

    #[test]
    fn a_population_adds_its_trains() {
        let trains = [
            vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
            vec![0.0, 1.0, 0.0, 1.0, 0.0],
        ];
        let sum = instantaneous_rate(&[1.0; 5], 0.001, "gaussian", 1.0).unwrap();
        close(&population_rate(&trains, 0.001, 1.0).unwrap(), &sum);
        assert!(population_rate(&[], 0.001, 1.0).unwrap().is_empty());
    }

    #[test]
    fn a_histogram_has_the_width_of_its_steps() {
        // 2.5 ms at steps of 1 ms make bins of 2 ms; a spike in each step is 1000 Hz.
        let (rates, centres) = psth(&[vec![1.0; 7]], 2.5, 0.001).unwrap();
        close(&rates, &[1000.0; 3]);
        close(&centres, &[1.0, 3.0, 5.0]);
    }

    #[test]
    fn a_trial_counts_as_far_as_it_lasts() {
        let trials = [vec![1.0; 20], vec![0.0; 12], vec![]];
        let (rates, centres) = psth(&trials, 5.0, 0.001).unwrap();
        close(&rates, &[500.0, 500.0, 1000.0, 1000.0]);
        close(&centres, &[2.5, 7.5, 12.5, 17.5]);
        assert!(psth(&[], 5.0, 0.001).unwrap().0.is_empty());
    }

    #[test]
    fn unusable_arguments_are_refused() {
        let refused = instantaneous_rate(&[1.0], 0.001, "triangular", 1.0).unwrap_err();
        assert_eq!(refused, "Unknown kernel: triangular");
        assert!(instantaneous_rate(&[1.0], 0.0, "gaussian", 1.0).is_err());
        assert!(population_rate(&[vec![1.0]], 0.001, -1.0).is_err());
        assert!(psth(&[], -5.0, 0.001).is_err());
    }
}
