// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Signed current response on a discrete observation clock

//! Standalone numerical counterpart to the Studio signed frequency sweep.

use std::f64::consts::TAU;

use super::{logspace, AnalysisConfig};

/// Phase is measured relative to the maximum of the signed current.
pub const PHASE_REFERENCE: &str = "signed-drive-maximum";
/// Vector strength below which the spike phases do not resolve a phase.
pub const MIN_PHASE_VECTOR_STRENGTH: f64 = 0.01;

/// Signed drive `bias * (1 + depth * sin(2π f t))` at one sweep frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrequencyDrive {
    pub bias: f64,
    pub depth: f64,
    pub frequency_hz: f64,
}

/// Observed simulator clock and zero-based indices of post-step spikes.
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyObservation {
    pub step_ms: f64,
    pub n_steps: usize,
    pub spike_indices: Vec<usize>,
}

/// Ordered positive frequency range, signed bias, and optional preflight clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrequencySweep {
    pub min_hz: f64,
    pub max_hz: f64,
    pub points: usize,
    pub bias: f64,
    pub depth: f64,
    pub effective_step_ms: Option<f64>,
}

/// What the observed clock and spike train can determine at one frequency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrequencyPointStatus {
    InsufficientSampling,
    IncompleteCycle,
    Silent,
    PhaseUnresolved,
    Measured,
}

/// Whole-cycle metrics and half-step angular resolution at one frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyPoint {
    pub frequency_hz: f64,
    pub status: FrequencyPointStatus,
    pub cycles: usize,
    pub samples_per_period: Option<f64>,
    pub rate_hz: Option<f64>,
    pub modulation_hz: Option<f64>,
    pub gain: Option<f64>,
    pub phase_lag_deg: Option<f64>,
    pub vector_strength: Option<f64>,
    pub phase_quantization_deg: Option<f64>,
}

impl FrequencyPoint {
    /// Initialise an unmeasured point before testing the clock or spikes.
    fn unmeasured(frequency_hz: f64) -> Self {
        Self {
            frequency_hz,
            status: FrequencyPointStatus::InsufficientSampling,
            cycles: 0,
            samples_per_period: None,
            rate_hz: None,
            modulation_hz: None,
            gain: None,
            phase_lag_deg: None,
            vector_strength: None,
            phase_quantization_deg: None,
        }
    }

    /// Predict an unmeasurable point before constructing an aliased drive.
    fn undersampled(frequency_hz: f64, step_ms: f64) -> Option<Self> {
        (frequency_hz >= 500.0 / step_ms).then(|| Self {
            samples_per_period: Some((1000.0 / step_ms) / frequency_hz),
            ..Self::unmeasured(frequency_hz)
        })
    }
}

/// Measured points and their signed-drive conventions, in requested order.
#[derive(Debug, Clone, PartialEq)]
pub struct SignedFrequencyResponse {
    pub points: Vec<FrequencyPoint>,
    pub bias: f64,
    pub depth: f64,
    pub amplitude: f64,
    pub phase_reference: &'static str,
    pub minimum_phase_vector_strength: f64,
}

/// Measure the first rate harmonic and its lag relative to the signed drive maximum.
///
/// The callback receives both the configured sine and its DC bias. Aliases are
/// refused before simulation when the effective clock is known and checked
/// again against the observed clock. A point needs a whole drive cycle.
///
/// # Errors
///
/// Returns an error when the drive, frequency range, or clock is invalid,
/// when the gain cannot be represented, or when the simulator fails.
pub fn signed_frequency_response<F>(
    simulate: F,
    base_config: &AnalysisConfig,
    sweep: FrequencySweep,
) -> Result<SignedFrequencyResponse, String>
where
    F: Fn(&AnalysisConfig, FrequencyDrive) -> Result<FrequencyObservation, String>,
{
    let amplitude = sweep.depth * sweep.bias.abs();
    if !sweep.bias.is_finite() || sweep.bias == 0.0 {
        return Err("the frequency response needs a non-zero, finite bias current".into());
    }
    if !(0.0 < sweep.depth && sweep.depth < 1.0 && amplitude > 0.0) {
        return Err("depth must lie in (0, 1) and give a non-zero modulation amplitude".into());
    }
    if !(0.0 < sweep.min_hz && sweep.min_hz <= sweep.max_hz && sweep.max_hz.is_finite())
        || sweep.points == 0
    {
        return Err("frequency sweep needs positive finite bounds in ascending order".into());
    }
    if let Some(step_ms) = sweep.effective_step_ms {
        validate_clock(step_ms)?;
    }
    let frequencies = if sweep.min_hz == sweep.max_hz || sweep.points == 1 {
        vec![sweep.min_hz; sweep.points]
    } else {
        let mut frequencies = logspace(sweep.min_hz.log10(), sweep.max_hz.log10(), sweep.points);
        frequencies[0] = sweep.min_hz;
        frequencies[sweep.points - 1] = sweep.max_hz;
        frequencies
    };
    let mut points = Vec::with_capacity(frequencies.len());
    for frequency_hz in frequencies {
        let undersampled = sweep
            .effective_step_ms
            .and_then(|step| FrequencyPoint::undersampled(frequency_hz, step));
        if let Some(point) = undersampled {
            points.push(point);
            continue;
        }
        let drive = FrequencyDrive {
            bias: sweep.bias,
            depth: sweep.depth,
            frequency_hz,
        };
        let mut config = base_config.clone();
        config.protocol = Some("sine".into());
        config.frequency_hz = Some(frequency_hz);
        config.current = sweep.depth * sweep.bias;
        points.push(measure(&simulate(&config, drive)?, drive, amplitude)?);
    }
    Ok(SignedFrequencyResponse {
        points,
        bias: sweep.bias,
        depth: sweep.depth,
        amplitude,
        phase_reference: PHASE_REFERENCE,
        minimum_phase_vector_strength: MIN_PHASE_VECTOR_STRENGTH,
    })
}

/// Require a finite positive preflight or observed sample interval.
fn validate_clock(step_ms: f64) -> Result<(), String> {
    if step_ms.is_finite() && step_ms > 0.0 {
        Ok(())
    } else {
        Err("the frequency response needs a positive effective simulation step".into())
    }
}

/// Measure over the largest whole number of cycles on the observed post-step clock.
fn measure(
    observation: &FrequencyObservation,
    drive: FrequencyDrive,
    amplitude: f64,
) -> Result<FrequencyPoint, String> {
    let step = observation.step_ms;
    validate_clock(step)?;
    let frequency = drive.frequency_hz;
    if let Some(point) = FrequencyPoint::undersampled(frequency, step) {
        return Ok(point);
    }
    let period = 1000.0 / frequency;
    let samples = period / step;
    let cycles = (observation.n_steps as f64 * step / period + 1e-9).floor() as usize;
    let mut point = FrequencyPoint {
        status: FrequencyPointStatus::IncompleteCycle,
        cycles,
        samples_per_period: samples.is_finite().then_some(samples),
        ..FrequencyPoint::unmeasured(frequency)
    };
    if cycles == 0 {
        return Ok(point);
    }
    let window = cycles as f64 * period;
    let (mut count, mut real, mut imag) = (0_usize, 0.0, 0.0);
    for &index in &observation.spike_indices {
        let time = (index as f64 + 1.0) * step;
        if time <= window {
            let (sin, cos) = (-TAU * (time / period)).sin_cos();
            count += 1;
            real += cos;
            imag += sin;
        }
    }
    point.rate_hz = Some(1000.0 * count as f64 / window);
    let magnitude = f64::hypot(real, imag);
    let modulation = 2000.0 * magnitude / window;
    let gain = modulation / amplitude;
    if !gain.is_finite() {
        return Err("gain exceeds the numerical range at this modulation amplitude".into());
    }
    point.modulation_hz = Some(modulation);
    point.gain = Some(gain);
    if count == 0 {
        point.status = FrequencyPointStatus::Silent;
        return Ok(point);
    }
    let strength = (magnitude / count as f64).min(1.0);
    point.vector_strength = Some(strength);
    if strength < MIN_PHASE_VECTOR_STRENGTH {
        point.status = FrequencyPointStatus::PhaseUnresolved;
        return Ok(point);
    }
    let peak = 90.0_f64.copysign(drive.bias);
    point.phase_lag_deg =
        Some((-imag.atan2(real).to_degrees() - peak + 180.0).rem_euclid(360.0) - 180.0);
    point.phase_quantization_deg = Some(180.0 * (step / period));
    point.status = FrequencyPointStatus::Measured;
    Ok(point)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build the same fixed-clock drive range available through Studio.
    fn fixture() -> (AnalysisConfig, FrequencySweep) {
        let config = AnalysisConfig {
            params: Vec::new(),
            dt: 1.0,
            duration: 200.0,
            current: 0.0,
            protocol: None,
            frequency_hz: None,
        };
        let sweep = FrequencySweep {
            min_hz: 20.0,
            max_hz: 20.0,
            points: 3,
            bias: 4.0,
            depth: 0.5,
            effective_step_ms: Some(config.dt),
        };
        (config, sweep)
    }

    /// Integrate the held current with the threshold used by the API oracle.
    fn square_current(config: &AnalysisConfig, drive: FrequencyDrive) -> FrequencyObservation {
        assert_eq!(config.protocol.as_deref(), Some("sine"));
        assert_eq!(config.frequency_hz, Some(drive.frequency_hz));
        assert_eq!(config.current, drive.depth * drive.bias);
        let step_ms = config.dt;
        let n_steps = (config.duration / step_ms) as usize;
        let mut v = 0.0;
        let mut spike_indices = vec![];
        for idx in 0..n_steps {
            let current = drive.bias
                + config.current * (TAU * drive.frequency_hz * idx as f64 * step_ms / 1000.0).sin();
            v += current * current * step_ms;
            if v > 70.123 {
                spike_indices.push(idx);
                v = 0.0;
            }
        }
        FrequencyObservation {
            step_ms,
            n_steps,
            spike_indices,
        }
    }

    #[test]
    fn signed_current_matches_the_public_simulation_oracle() {
        let (config, sweep) = fixture();
        for (bias, phase) in [(4.0, 8.2636469839), (-4.0, -171.7363530161)] {
            let result = signed_frequency_response(
                |config, drive| Ok(square_current(config, drive)),
                &config,
                FrequencySweep { bias, ..sweep },
            )
            .unwrap();
            assert_eq!(result.phase_reference, "signed-drive-maximum");
            assert_eq!(result.minimum_phase_vector_strength, 0.01);
            assert_eq!(result.amplitude, 2.0);
            for point in result.points {
                assert_eq!(point.status, FrequencyPointStatus::Measured);
                assert_eq!(point.cycles, 4);
                assert_eq!(point.rate_hz, Some(220.0));
                assert_eq!(point.samples_per_period, Some(50.0));
                assert!((point.gain.unwrap() - 90.31586819325302).abs() < 1e-10);
                assert!((point.phase_lag_deg.unwrap() - phase).abs() < 1e-10);
                assert!((point.phase_quantization_deg.unwrap() - 3.6).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn nyquist_and_clock_disagreement_refuse_measurement() {
        let (config, sweep) = fixture();
        for frequency in [500.0, 501.0, 1020.0, 1e308] {
            for clock in [Some(1.0), Some(0.1), None] {
                let result = signed_frequency_response(
                    |config, drive| {
                        assert_ne!(clock, Some(1.0));
                        Ok(square_current(config, drive))
                    },
                    &config,
                    FrequencySweep {
                        min_hz: frequency,
                        max_hz: frequency,
                        effective_step_ms: clock,
                        ..sweep
                    },
                )
                .unwrap();
                assert!(result.points.iter().all(|point| {
                    point.status == FrequencyPointStatus::InsufficientSampling
                        && point.samples_per_period.unwrap() <= 2.0
                        && point.rate_hz.is_none()
                        && point.gain.is_none()
                        && point.phase_lag_deg.is_none()
                }));
            }
        }
        let result = signed_frequency_response(
            |config, drive| Ok(square_current(config, drive)),
            &config,
            FrequencySweep {
                min_hz: 499.0,
                max_hz: 500.0,
                ..sweep
            },
        )
        .unwrap();
        assert_eq!(result.points[0].frequency_hz, 499.0);
        assert!(result.points[0].samples_per_period.unwrap() > 2.0);
        assert!(result.points[0].rate_hz.is_some());
        assert_eq!(result.points[2].frequency_hz, 500.0);
        assert_eq!(
            result.points[2].status,
            FrequencyPointStatus::InsufficientSampling
        );
    }

    #[test]
    fn cycle_silence_and_weak_modulation_have_distinct_results() {
        let (config, sweep) = fixture();
        use FrequencyPointStatus::{IncompleteCycle, PhaseUnresolved, Silent};
        for (steps, spikes, status, rate) in [
            (49, vec![4], IncompleteCycle, None),
            (200, vec![], Silent, Some(0.0)),
            (
                200,
                (4..200).step_by(5).collect(),
                PhaseUnresolved,
                Some(200.0),
            ),
        ] {
            let result = signed_frequency_response(
                |_, _| {
                    Ok(FrequencyObservation {
                        step_ms: 1.0,
                        n_steps: steps,
                        spike_indices: spikes.clone(),
                    })
                },
                &config,
                sweep,
            )
            .unwrap();
            for point in result.points {
                assert_eq!(point.status, status);
                assert_eq!(point.rate_hz, rate);
                assert_eq!(point.phase_lag_deg, None);
                assert_eq!(point.phase_quantization_deg, None);
            }
        }
        let result = signed_frequency_response(
            |config, drive| Ok(square_current(config, drive)),
            &config,
            FrequencySweep {
                min_hz: 1e-310,
                max_hz: 1e-310,
                points: 1,
                ..sweep
            },
        )
        .unwrap();
        assert_eq!(result.points[0].samples_per_period, None);
        assert_eq!(result.points[0].status, IncompleteCycle);
    }

    #[test]
    fn invalid_inputs_and_unrepresentable_gain_return_errors() {
        let (config, sweep) = fixture();
        for invalid in [
            FrequencySweep { bias: 0.0, ..sweep },
            FrequencySweep {
                depth: 1.0,
                ..sweep
            },
            FrequencySweep {
                min_hz: 0.0,
                ..sweep
            },
            FrequencySweep {
                min_hz: 21.0,
                ..sweep
            },
            FrequencySweep { points: 0, ..sweep },
            FrequencySweep {
                effective_step_ms: Some(f64::INFINITY),
                ..sweep
            },
        ] {
            assert!(signed_frequency_response(|_, _| unreachable!(), &config, invalid).is_err());
        }
        let invalid_clock = signed_frequency_response(
            |_, _| {
                Ok(FrequencyObservation {
                    step_ms: 0.0,
                    n_steps: 200,
                    spike_indices: vec![4],
                })
            },
            &config,
            sweep,
        )
        .unwrap_err();
        assert!(invalid_clock.contains("effective simulation step"));
        let bad_gain = signed_frequency_response(
            |_, _| {
                Ok(FrequencyObservation {
                    step_ms: 1.0,
                    n_steps: 200,
                    spike_indices: vec![4],
                })
            },
            &config,
            FrequencySweep {
                bias: 1e-310,
                ..sweep
            },
        )
        .unwrap_err();
        assert!(bad_gain.contains("gain exceeds"));
    }
}
