// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — source-faithful Benda-Herz universal adaptation

//! Benda–Herz equations (8) and (45), specialized to the paper's square-root
//! onset curve and linear steady-state adaptation example.

/// Deterministic Benda–Herz universal rate-adaptation neuron.
#[derive(Clone, Debug)]
pub struct BendaHerzNeuron {
    /// Adaptation variable.
    pub a: f64,
    /// Phase of the deterministic spike generator in `[0, 1)`.
    pub phase: f64,
    /// Gain of `f0(x) = onset_gain * sqrt(max(x-rheobase, 0))`.
    pub onset_gain: f64,
    /// Onset-current offset.
    pub rheobase: f64,
    /// Slope in `A_inf(f) = adaptation_slope * f`.
    pub adaptation_slope: f64,
    /// Adaptation time constant in milliseconds.
    pub tau_a: f64,
    /// Sample interval in milliseconds.
    pub dt: f64,
}

impl Default for BendaHerzNeuron {
    fn default() -> Self {
        Self::new()
    }
}

impl BendaHerzNeuron {
    /// Construct the paper-example specialization at rest.
    #[must_use]
    pub fn new() -> Self {
        Self {
            a: 0.0,
            phase: 0.0,
            onset_gain: 60.0,
            rheobase: 0.0,
            adaptation_slope: 0.1,
            tau_a: 100.0,
            dt: 0.1,
        }
    }

    fn rate(&self, current: f64, a: f64) -> f64 {
        self.onset_gain * (current - a - self.rheobase).max(0.0).sqrt()
    }

    /// Derivatives of the adaptation and the phase at one stage, or `None` where a value leaves
    /// the finite numbers. A stage below zero counts as zero: adaptation is never negative.
    fn rhs(&self, current: f64, stage: f64) -> Option<(f64, f64)> {
        let a = stage.max(0.0);
        if !stage.is_finite() || !(current - a).is_finite() {
            return None;
        }
        let rate = self.rate(current, a);
        if !rate.is_finite() {
            return None;
        }
        Some((
            (self.adaptation_slope * rate - a) / self.tau_a,
            rate / 1000.0,
        ))
    }

    /// The adaptation and the phase after one Runge-Kutta step, before the reset.
    fn candidate(&self, current: f64) -> Option<(f64, f64)> {
        let (k1a, k1p) = self.rhs(current, self.a)?;
        let (k2a, k2p) = self.rhs(current, self.a + 0.5 * self.dt * k1a)?;
        let (k3a, k3p) = self.rhs(current, self.a + 0.5 * self.dt * k2a)?;
        let (k4a, k4p) = self.rhs(current, self.a + self.dt * k3a)?;
        let scale = self.dt / 6.0;
        let next_a = self.a + scale * (k1a + 2.0 * k2a + 2.0 * k3a + k4a);
        let next_phase = self.phase + scale * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        (next_a.is_finite() && next_a >= 0.0 && (0.0..2.0).contains(&next_phase))
            .then_some((next_a, next_phase))
    }

    /// Advance one sample, returning `-1` if validation fails atomically.
    ///
    /// The validation covers the current, the parameters, the state after the step and that every
    /// Runge-Kutta stage is finite.
    pub fn step(&mut self, current: f64) -> i32 {
        if !self.valid() || !current.is_finite() {
            return -1;
        }
        let Some((next_a, next_phase)) = self.candidate(current) else {
            return -1;
        };
        self.a = next_a;
        if next_phase >= 1.0 {
            self.phase = 0.0;
            1
        } else {
            self.phase = next_phase;
            0
        }
    }

    /// Reset both source state variables.
    pub fn reset(&mut self) {
        self.a = 0.0;
        self.phase = 0.0;
    }

    /// Validate parameters and state.
    #[must_use]
    pub fn valid(&self) -> bool {
        self.a.is_finite()
            && self.a >= 0.0
            && self.phase.is_finite()
            && (0.0..1.0).contains(&self.phase)
            && self.onset_gain.is_finite()
            && self.onset_gain > 0.0
            && self.rheobase.is_finite()
            && self.adaptation_slope.is_finite()
            && self.adaptation_slope >= 0.0
            && self.tau_a.is_finite()
            && self.tau_a > 0.0
            && self.dt.is_finite()
            && self.dt > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_paper_example() {
        let neuron = BendaHerzNeuron::new();
        assert_eq!(neuron.onset_gain, 60.0);
        assert_eq!(neuron.adaptation_slope, 0.1);
        assert_eq!(neuron.a, 0.0);
        assert_eq!(neuron.phase, 0.0);
    }

    #[test]
    fn phase_spike_is_deterministic() {
        let mut left = BendaHerzNeuron::new();
        let mut right = BendaHerzNeuron::new();
        left.phase = 0.99;
        right.phase = 0.99;
        left.dt = 1.0;
        right.dt = 1.0;
        left.adaptation_slope = 0.0;
        right.adaptation_slope = 0.0;
        assert_eq!(left.step(1.0), 1);
        assert_eq!(right.step(1.0), 1);
        assert_eq!(left.phase, 0.0);
        assert_eq!(left.phase, right.phase);
        assert_eq!(left.a, right.a);
    }

    #[test]
    fn invalid_transition_is_atomic() {
        let mut neuron = BendaHerzNeuron::new();
        neuron.a = 0.5;
        neuron.phase = 0.5;
        neuron.onset_gain = 1.0e6;
        neuron.dt = 1.0;
        assert_eq!(neuron.step(1.0e6), -1);
        assert_eq!(neuron.a, 0.5);
        assert_eq!(neuron.phase, 0.5);
    }

    #[test]
    fn a_stage_or_a_state_out_of_the_model_is_refused() {
        let refused = [
            (
                BendaHerzNeuron {
                    a: 1.0,
                    tau_a: 0.1,
                    dt: 0.3,
                    ..BendaHerzNeuron::new()
                },
                0.0,
            ),
            (
                BendaHerzNeuron {
                    a: 1.7e308,
                    adaptation_slope: 0.0,
                    ..BendaHerzNeuron::new()
                },
                -1.7e308,
            ),
            (
                BendaHerzNeuron {
                    onset_gain: 1.0e200,
                    ..BendaHerzNeuron::new()
                },
                1.0e300,
            ),
            (
                BendaHerzNeuron {
                    onset_gain: 1.0e150,
                    adaptation_slope: 1.0e10,
                    ..BendaHerzNeuron::new()
                },
                1.0e300,
            ),
            (
                BendaHerzNeuron {
                    onset_gain: 1.0,
                    adaptation_slope: 1.0e307,
                    tau_a: 0.1,
                    dt: 2.0,
                    ..BendaHerzNeuron::new()
                },
                1.0,
            ),
            (
                BendaHerzNeuron {
                    a: 3.0,
                    onset_gain: 1.0,
                    adaptation_slope: 1.2e308,
                    tau_a: 1.0,
                    ..BendaHerzNeuron::new()
                },
                4.0,
            ),
        ];
        for (mut neuron, current) in refused {
            let before = (neuron.a, neuron.phase);
            assert_eq!(neuron.step(current), -1, "{neuron:?}");
            assert_eq!((neuron.a, neuron.phase), before);
        }
    }

    #[test]
    fn a_weak_drive_takes_the_adaptation_from_zero_to_the_drive() {
        let mut neuron = BendaHerzNeuron::new();
        for _ in 0..2000 {
            assert_eq!(neuron.step(1.0e-6), 0);
        }
        assert!((0.9e-6..=1.1e-6).contains(&neuron.a), "{neuron:?}");
    }

    #[test]
    fn reset_clears_both_state_variables() {
        let mut neuron = BendaHerzNeuron::new();
        neuron.a = 1.0;
        neuron.phase = 0.25;
        neuron.reset();
        assert_eq!(neuron.a, 0.0);
        assert_eq!(neuron.phase, 0.0);
    }
}
