// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Spike-LFP coupling: phase locking, coherence, phase

//! Phases and coherence of a spike train and the local field potential (LFP), with the results of the
//! Python module `spike_stats.lfp`.
//!
//! The phase functions read the phase of the whole signal that they get. Filter the LFP to the band
//! of interest first; a broadband signal has no single phase.

use rustfft::{num_complex::Complex64, FftPlanner};
use std::cmp::Ordering;
use std::f64::consts::PI;

use super::correlation::floats;
use super::distance::{bin_edges, bin_of};

/// Below this number of samples not even two half-overlapping segments of two samples fit.
const SHORTEST_RECORDING: usize = 9;

/// Magnitude-squared coherence of two signals (Welch 1967).
///
/// `|S_xy|^2 / (S_xx * S_yy)` needs spectra that are averaged over segments; of a single one it is 1
/// at every frequency. The segments overlap by half, lose their mean and carry a Hann window.
/// Independent signals give about 1 divided by the number of segments and not 0.
///
/// `segment` is the number of samples per segment; `None` cuts the recording into eight segments.
/// Returns the coherence, 0 where one of the signals has no power, and the frequencies (Hz); both
/// are empty without a segment length and with fewer than nine samples. A segment that does not fit
/// twice into the recording is refused, and a time step (s) that is not positive.
pub(super) fn averaged_coherence(
    x: &[f64],
    y: &[f64],
    dt: f64,
    segment: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err("dt must be finite and positive".to_string());
    }
    let n = x.len().min(y.len());
    let segment = match segment {
        None if n < SHORTEST_RECORDING => return Ok((vec![], vec![])),
        None => 2 * n / 9,
        Some(length) if length >= 2 && length <= 2 * n / 3 => length,
        Some(length) => {
            return Err(format!(
                "segment must be at least 2 and fit twice into {n} samples with half overlap, \
                 got {length}"
            ))
        }
    };
    let hann: Vec<f64> = (0..segment)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / segment as f64).cos())
        .collect();
    let fft = FftPlanner::new().plan_fft_forward(segment);
    let spectrum = |signal: &[f64]| {
        let mean = signal.iter().sum::<f64>() / segment as f64;
        let mut values: Vec<Complex64> = signal
            .iter()
            .zip(&hann)
            .map(|(value, weight)| Complex64::new((value - mean) * weight, 0.0))
            .collect();
        fft.process(&mut values);
        values
    };

    let n_freqs = segment / 2 + 1;
    let mut cross = vec![Complex64::new(0.0, 0.0); n_freqs];
    let (mut power_x, mut power_y) = (vec![0.0_f64; n_freqs], vec![0.0_f64; n_freqs]);
    for start in (0..=n - segment).step_by(segment - segment / 2) {
        let a = spectrum(&x[start..start + segment]);
        let b = spectrum(&y[start..start + segment]);
        for k in 0..n_freqs {
            cross[k] += a[k].conj() * b[k];
            power_x[k] += a[k].norm_sqr();
            power_y[k] += b[k].norm_sqr();
        }
    }
    let coherence = (0..n_freqs)
        .map(|k| {
            let power = power_x[k] * power_y[k];
            if power > 0.0 {
                (cross[k].norm_sqr() / power).min(1.0)
            } else {
                0.0
            }
        })
        .collect();
    let freqs = (0..n_freqs)
        .map(|k| k as f64 / (segment as f64 * dt))
        .collect();
    Ok((coherence, freqs))
}

/// The phase of the analytic signal of the LFP without its mean; NaN if a sample is not finite.
fn instantaneous_phase(signal: &[f64]) -> Result<Vec<f64>, String> {
    if signal.windows(2).all(|pair| pair[0] == pair[1]) {
        return Err("lfp_signal is constant and has no phase".to_string());
    }
    let n = signal.len();
    let mean = signal.iter().sum::<f64>() / n as f64;
    let mut values: Vec<Complex64> = signal
        .iter()
        .map(|value| Complex64::new(value - mean, 0.0))
        .collect();
    let mut planner = FftPlanner::new();
    planner.plan_fft_forward(n).process(&mut values);
    // The analytic signal has no negative frequencies, and the positive ones count twice.
    for (k, value) in values.iter_mut().enumerate().skip(1) {
        *value *= match (2 * k).cmp(&n) {
            Ordering::Less => 2.0,
            Ordering::Equal => 1.0,
            Ordering::Greater => 0.0,
        };
    }
    planner.plan_fft_inverse(n).process(&mut values);
    Ok(values.iter().map(|value| value.arg()).collect())
}

/// Phase-locking value of spikes and the LFP phase.
///
/// `|mean(exp(i * phase))|` over the phases of the analytic signal at the spikes: 1 when all spikes
/// fall on one phase, near 0 when they fall on any; 0 without spikes and NaN if a sample is not
/// finite. A signal that is constant is refused.
pub fn phase_locking_value(binary_train: &[i32], lfp_signal: &[f64]) -> Result<f64, String> {
    let n = binary_train.len().min(lfp_signal.len());
    if !binary_train[..n].iter().any(|&spike| spike > 0) {
        return Ok(0.0);
    }
    let phases = instantaneous_phase(&lfp_signal[..n])?;
    let at_spikes: Vec<Complex64> = phases
        .iter()
        .zip(binary_train)
        .filter(|(_, &spike)| spike > 0)
        .map(|(&phase, _)| Complex64::from_polar(1.0, phase))
        .collect();
    Ok(at_spikes.iter().sum::<Complex64>().norm() / at_spikes.len() as f64)
}

/// Magnitude-squared coherence between a spike train and the LFP (Welch 1967).
///
/// `|S_xy|^2 / (S_xx * S_yy)` with spectra averaged over half-overlapping Hann segments of `segment`
/// samples; `None` cuts the recording into eight. Returns `(coherence, freqs_hz)`, both empty without
/// a segment length and with fewer than nine samples. A segment that does not fit twice is refused.
pub fn spike_field_coherence(
    binary_train: &[i32],
    lfp_signal: &[f64],
    dt: f64,
    segment: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    averaged_coherence(&floats(binary_train), lfp_signal, dt, segment)
}

/// Number of spikes by the LFP phase at which they fall.
///
/// Returns `(counts, bin_centres_rad)` of equal bins between -pi and pi. A signal that is constant is
/// refused; one with a sample that is not finite has no phase to count.
pub fn spike_phase_histogram(
    binary_train: &[i32],
    lfp_signal: &[f64],
    n_bins: usize,
) -> Result<(Vec<i64>, Vec<f64>), String> {
    let n = binary_train.len().min(lfp_signal.len());
    let phases = instantaneous_phase(&lfp_signal[..n])?;
    if n_bins == 0 {
        return Ok((vec![], vec![]));
    }
    let edges = bin_edges(-PI, PI, n_bins)?;
    let mut counts = vec![0_i64; n_bins];
    for (&phase, &spike) in phases.iter().zip(binary_train) {
        if spike > 0 {
            if let Some(bin) = bin_of(phase, &edges) {
                counts[bin] += 1;
            }
        }
    }
    let centres = edges
        .windows(2)
        .map(|edge| (edge[0] + edge[1]) / 2.0)
        .collect();
    Ok((counts, centres))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn close(got: f64, wanted: f64) {
        assert!((got - wanted).abs() < 1e-12, "{got} is not {wanted}");
    }

    /// Ten periods of a cosine of 100 samples; sample k has the phase `2 pi k / 100`.
    fn cosine() -> Vec<f64> {
        (0..1000)
            .map(|k| (2.0 * PI * k as f64 / 100.0).cos())
            .collect()
    }

    /// A spike at the given samples of every period.
    fn train(samples: &[usize]) -> Vec<i32> {
        (0..1000)
            .map(|k| i32::from(samples.contains(&(k % 100))))
            .collect()
    }

    // ── phase_locking_value ─────────────────────────────────────────

    #[test]
    fn one_phase_of_every_period_gives_one() {
        for sample in [0, 10, 25, 60, 99] {
            close(
                phase_locking_value(&train(&[sample]), &cosine()).unwrap(),
                1.0,
            );
        }
    }

    /// Two phases with the angle d between them give `cos(d / 2)`; opposite phases give 0. An offset
    /// of the signal changes nothing.
    #[test]
    fn several_phases_give_the_length_of_their_mean() {
        let shifted: Vec<f64> = cosine().iter().map(|value| value + 7.0).collect();
        for (samples, wanted) in [
            (&[0, 25][..], 0.5_f64.sqrt()),
            (&[10, 20], (PI / 10.0).cos()),
            (&[0, 50], 0.0),
            (&[5, 30, 55, 80], 0.0),
        ] {
            close(
                phase_locking_value(&train(samples), &cosine()).unwrap(),
                wanted,
            );
            close(
                phase_locking_value(&train(samples), &shifted).unwrap(),
                wanted,
            );
        }
    }

    /// Three samples of a cosine have the phases 0 and plus and minus 120 degrees.
    #[test]
    fn an_odd_number_of_samples_has_no_middle_frequency() {
        let phases = instantaneous_phase(&[1.0, -0.5, -0.5]).unwrap();
        close(phases[0], 0.0);
        close(phases[1], 2.0 * PI / 3.0);
        close(phases[2], -2.0 * PI / 3.0);
    }

    #[test]
    fn a_signal_without_a_phase_is_refused() {
        let spikes = train(&[0]);
        // The mean of 0.1 is not exactly 0.1, so what is left after it is not exactly 0.
        for signal in [vec![0.1; 1000], vec![]] {
            let message = phase_locking_value(&spikes, &signal);
            if signal.is_empty() {
                assert_eq!(message, Ok(0.0));
            } else {
                assert!(message.unwrap_err().contains("constant"));
            }
            assert!(spike_phase_histogram(&spikes, &signal, 4).is_err());
        }
    }

    /// One sample that is not finite spoils the spectrum and so every phase.
    #[test]
    fn a_signal_that_is_not_finite_has_no_phase_to_count() {
        let spikes = train(&[0]);
        for bad in [f64::NAN, f64::INFINITY] {
            let mut broken = cosine();
            broken[3] = bad;
            assert!(phase_locking_value(&spikes, &broken).unwrap().is_nan());
            assert_eq!(phase_locking_value(&[0; 1000], &broken), Ok(0.0));
            let (counts, _) = spike_phase_histogram(&spikes, &broken, 4).unwrap();
            assert_eq!(counts, [0; 4]);
        }
    }

    // ── spike_phase_histogram ───────────────────────────────────────

    /// Ten spikes each at 18, 108 and 342 degrees, which is -18; every quarter turn is a bin.
    #[test]
    fn spikes_are_counted_at_their_phases() {
        let (counts, centres) = spike_phase_histogram(&train(&[5, 30, 95]), &cosine(), 4).unwrap();
        assert_eq!(counts, [0, 10, 10, 10]);
        let wanted = [-0.75 * PI, -0.25 * PI, 0.25 * PI, 0.75 * PI];
        centres
            .iter()
            .zip(wanted)
            .for_each(|(&got, value)| close(got, value));
        let (silent, _) = spike_phase_histogram(&[0; 1000], &cosine(), 4).unwrap();
        assert_eq!(silent, [0; 4]);
        let nothing = spike_phase_histogram(&[1; 1000], &cosine(), 0);
        assert_eq!(nothing, Ok((vec![], vec![])));
    }

    // ── averaged_coherence, spike_field_coherence ───────────────────

    /// Two segments of two samples: the window keeps only the second sample, which is half of the
    /// step between the two after the mean is gone. The steps (1, 1) and (1, -1) have no common part,
    /// and (1, 1) and (1, 3) the coherence `4^2 / (2 * 10)`, at both frequencies.
    #[test]
    fn coherence_of_two_short_segments_by_hand() {
        let x = [0.0, 1.0, 2.0];
        let (none, freqs) = averaged_coherence(&x, &[0.0, 1.0, 0.0], 0.25, Some(2)).unwrap();
        assert_eq!(freqs, [0.0, 2.0]);
        none.iter().for_each(|&got| close(got, 0.0));
        let (part, _) = averaged_coherence(&x, &[0.0, 1.0, 4.0], 0.25, Some(2)).unwrap();
        part.iter().for_each(|&got| close(got, 0.8));
    }

    /// A signal and a multiple of itself have the coherence 1, independent ones about 1 divided by
    /// the number of segments: with 199 of them the mean over 101 frequencies is below 0.01.
    #[test]
    fn coherence_tells_a_copy_from_an_independent_signal() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let mut signal = || -> Vec<f64> { (0..20_000).map(|_| rng.random::<f64>()).collect() };
        let (x, y) = (signal(), signal());
        let copy: Vec<f64> = x.iter().map(|value| 3.0 - 2.0 * value).collect();
        let (same, _) = averaged_coherence(&x, &copy, 0.001, Some(200)).unwrap();
        same.iter().for_each(|&got| close(got, 1.0));
        let (other, _) = averaged_coherence(&x, &y, 0.001, Some(200)).unwrap();
        assert!(other.iter().sum::<f64>() / 101.0 < 0.01);
    }

    /// Without a length there are eight segments, here of 200 samples, and the train counts as it is.
    #[test]
    fn the_recording_is_cut_into_eight_segments() {
        let mut rng = ChaCha8Rng::seed_from_u64(12);
        let lfp: Vec<f64> = (0..900).map(|_| rng.random::<f64>()).collect();
        let spikes: Vec<i32> = lfp.iter().map(|&value| i32::from(value > 0.9)).collect();
        let train: Vec<f64> = spikes.iter().map(|&spike| f64::from(spike)).collect();
        let (sfc, freqs) = spike_field_coherence(&spikes, &lfp, 0.001, None).unwrap();
        assert_eq!(freqs.len(), 101);
        close(freqs[1], 5.0);
        let given = averaged_coherence(&train, &lfp, 0.001, Some(200)).unwrap();
        assert_eq!((sfc, freqs), given);
        let shorter = spike_field_coherence(&spikes, &lfp, 0.001, Some(50)).unwrap();
        assert_eq!(shorter.1.len(), 26);
    }

    #[test]
    fn a_recording_without_power_or_segments_has_no_coherence() {
        let coherence = |train: &[i32]| spike_field_coherence(train, &cosine(), 0.001, None);
        assert_eq!(coherence(&[0; 1000]).unwrap().0, [0.0; 112]);
        assert_eq!(coherence(&[1; 8]), Ok((vec![], vec![])));
        for (length, dt) in [(1, 0.001), (667, 0.001), (2, 0.0), (2, f64::NAN)] {
            assert!(averaged_coherence(&cosine(), &cosine(), dt, Some(length)).is_err());
        }
        assert!(averaged_coherence(&cosine(), &cosine(), 0.001, Some(666)).is_ok());
    }
}
