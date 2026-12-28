// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Brunel-Wang Neuron Model

//! Brunel-Wang (2001) pyramidal-cell LIF dynamics.

#![deny(missing_docs)]

// ═══════════════════════════════════════════════════════════════════
// Brunel-Wang LIF with NMDA/AMPA/GABA
// ═══════════════════════════════════════════════════════════════════

/// Picofarads in a nanofarad: nS times mV is pA, and pA over pF is mV/ms.
const PF_PER_NF: f64 = 1000.0;

/// Brunel-Wang 2001 — LIF with NMDA (Mg²⁺ block), AMPA, and GABA synaptic
/// conductances for decision-making and working memory circuits.
///
/// Key feature: voltage-dependent NMDA conductance via Mg²⁺ block factor
/// `1 / (1 + [Mg²⁺]/3.57 · exp(-0.062·V))`. This creates positive feedback
/// that sustains persistent activity in recurrent circuits.
///
/// The single-current interface routes external input to i_ampa_ext; recurrent
/// AMPA/NMDA/GABA inputs are zero (use the multi-arg `step_full()` for
/// network simulations).
///
/// Brunel, N. & Wang, X.J., J Comput Neurosci 11:63, 2001.
#[derive(Clone, Debug)]
pub struct BrunelWangNeuron {
    /// Membrane voltage (mV).
    pub v: f64,
    /// Leak reversal potential (mV).
    pub v_rest: f64,
    /// Post-event reset voltage (mV).
    pub v_reset: f64,
    /// Event threshold (mV).
    pub v_threshold: f64,
    /// Pyramidal membrane time constant from C_m/g_m (ms).
    pub tau_m: f64,
    /// Absolute refractory period (ms).
    pub tau_ref: f64,
    /// External AMPA conductance per aggregate gate (nS).
    pub g_ampa_ext: f64,
    /// Recurrent AMPA conductance per aggregate gate (nS).
    pub g_ampa_rec: f64,
    /// Recurrent NMDA conductance per aggregate gate (nS).
    pub g_nmda: f64,
    /// GABA conductance per aggregate gate (nS).
    pub g_gaba: f64,
    /// AMPA reversal potential (mV).
    pub v_ampa: f64,
    /// NMDA reversal potential (mV).
    pub v_nmda: f64,
    /// GABA reversal potential (mV).
    pub v_gaba: f64,
    /// Membrane capacitance (nF) dividing the summed synaptic current:
    /// `dv/dt = -(v - v_rest) / tau_m + I_syn / (1000 * c_m)`, with the current in pA.
    pub c_m: f64,
    /// Extracellular magnesium concentration in the NMDA block (mM).
    pub mg_conc: f64,
    /// Midpoint Runge-Kutta step (ms); one per step call.
    pub dt: f64,
    /// Absolute refractory time remaining (ms).
    pub ref_remaining: f64,
    /// Scale applied to the input of [`BrunelWangNeuron::step`] before it becomes the
    /// external AMPA gate.
    pub gain: f64,
}

impl BrunelWangNeuron {
    /// Construct the paper's pyramidal-cell defaults.
    pub fn new() -> Self {
        Self {
            v: -70.0,
            v_rest: -70.0,
            v_reset: -55.0,
            v_threshold: -50.0,
            tau_m: 20.0,
            tau_ref: 2.0,
            g_ampa_ext: 2.08,
            g_ampa_rec: 0.104,
            g_nmda: 0.327,
            g_gaba: 1.25,
            v_ampa: 0.0,
            v_nmda: 0.0,
            v_gaba: -70.0,
            c_m: 0.5,
            mg_conc: 1.0,
            dt: 0.1,
            ref_remaining: 0.0,
            gain: 1.0,
        }
    }

    /// Mg²⁺ block factor (Jahr & Stevens 1990).
    #[inline]
    fn nmda_mg_block(&self, v: f64) -> f64 {
        1.0 / (1.0 + self.mg_conc / 3.57 * (-0.062 * v).exp())
    }

    /// Advance one midpoint-RK2 step with four pre-aggregated channel gates.
    ///
    /// The operation is fail-closed: invalid configuration, input, or an
    /// intermediate leaves membrane and refractory state unchanged.
    pub fn try_step_full(
        &mut self,
        i_ampa_ext: f64,
        s_ampa_rec: f64,
        s_nmda_rec: f64,
        s_gaba: f64,
    ) -> Result<i32, String> {
        if !self.valid()
            || ![i_ampa_ext, s_ampa_rec, s_nmda_rec, s_gaba]
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        {
            return Err("invalid Brunel-Wang configuration or aggregate gate".into());
        }
        if self.ref_remaining > 0.0 {
            self.v = self.v_reset;
            self.ref_remaining = (self.ref_remaining - self.dt).max(0.0);
            return Ok(0);
        }

        let v = self.v;
        let k1 = self.derivative(v, i_ampa_ext, s_ampa_rec, s_nmda_rec, s_gaba);
        let midpoint = v + 0.5 * self.dt * k1;
        let k2 = self.derivative(midpoint, i_ampa_ext, s_ampa_rec, s_nmda_rec, s_gaba);
        let candidate = v + self.dt * k2;
        if !k1.is_finite() || !midpoint.is_finite() || !k2.is_finite() || !candidate.is_finite() {
            return Err("non-finite Brunel-Wang RK2 candidate".into());
        }
        self.v = candidate;

        if candidate >= self.v_threshold {
            self.v = self.v_reset;
            self.ref_remaining = self.tau_ref;
            Ok(1)
        } else {
            Ok(0)
        }
    }

    /// Compatibility wrapper for callers that cannot transport recoverable errors.
    pub fn step_full(
        &mut self,
        i_ampa_ext: f64,
        s_ampa_rec: f64,
        s_nmda_rec: f64,
        s_gaba: f64,
    ) -> i32 {
        self.try_step_full(i_ampa_ext, s_ampa_rec, s_nmda_rec, s_gaba)
            .unwrap_or(0)
    }

    fn derivative(&self, v: f64, ext: f64, ampa: f64, nmda: f64, gaba: f64) -> f64 {
        let i_ampa =
            -self.g_ampa_ext * (v - self.v_ampa) * ext - self.g_ampa_rec * (v - self.v_ampa) * ampa;
        let i_nmda = -self.g_nmda * self.nmda_mg_block(v) * (v - self.v_nmda) * nmda;
        let i_gaba = -self.g_gaba * (v - self.v_gaba) * gaba;
        -(v - self.v_rest) / self.tau_m + (i_ampa + i_nmda + i_gaba) / (PF_PER_NF * self.c_m)
    }

    fn valid(&self) -> bool {
        [
            self.v,
            self.v_rest,
            self.v_reset,
            self.v_threshold,
            self.tau_m,
            self.tau_ref,
            self.g_ampa_ext,
            self.g_ampa_rec,
            self.g_nmda,
            self.g_gaba,
            self.v_ampa,
            self.v_nmda,
            self.v_gaba,
            self.c_m,
            self.mg_conc,
            self.dt,
            self.ref_remaining,
            self.gain,
        ]
        .iter()
        .all(|value| value.is_finite())
            && self.tau_m > 0.0
            && self.tau_ref > 0.0
            && self.c_m > 0.0
            && self.dt > 0.0
            && self.g_ampa_ext >= 0.0
            && self.g_ampa_rec >= 0.0
            && self.g_nmda >= 0.0
            && self.g_gaba >= 0.0
            && self.mg_conc >= 0.0
            && self.ref_remaining >= 0.0
    }

    /// Single-current interface: routes input to external AMPA drive.
    ///
    /// `gain * current` is used as the external AMPA gate of
    /// [`BrunelWangNeuron::try_step_full`] with the recurrent gates at zero, so it must be
    /// finite and non-negative; any refused step returns 0 and leaves the state unchanged.
    pub fn step(&mut self, current: f64) -> i32 {
        self.step_full(self.gain * current, 0.0, 0.0, 0.0)
    }

    /// Return the membrane potential to `v_rest` and end any refractory period; the
    /// parameters are kept.
    pub fn reset(&mut self) {
        self.v = self.v_rest;
        self.ref_remaining = 0.0;
    }

    /// Return the complete dynamic state.
    #[must_use]
    pub fn state(&self) -> (f64, f64) {
        (self.v, self.ref_remaining)
    }
}

impl Default for BrunelWangNeuron {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neurons::host_budget;

    #[test]
    fn default_matches_constructor_state() {
        let default = BrunelWangNeuron::default();
        let constructed = BrunelWangNeuron::new();
        assert_eq!(default.v, constructed.v);
    }

    #[test]
    fn brunel_wang_fires_with_ampa_ext() {
        let mut n = BrunelWangNeuron::new();
        let mut spikes = 0;
        for _ in 0..5000 {
            spikes += n.step(10.0);
        }
        assert!(
            spikes > 0,
            "Must fire with external AMPA drive, got {spikes}"
        );
        assert!(
            spikes < 5000,
            "Refractory dynamics must produce a non-saturated train, got {spikes}"
        );
    }

    #[test]
    fn brunel_wang_follows_the_units_of_its_fields() {
        // The external input of the paper, 800 synapses at 3 Hz with a decay of 2 ms, is a
        // gate of 4.8. It holds a cell without recurrent input just below the threshold.
        let mut n = BrunelWangNeuron::new();
        let spikes: i32 = (0..20_000).map(|_| n.step(4.8)).sum();
        assert_eq!(
            spikes, 0,
            "the published background input alone must not fire"
        );
        assert!((n.v - n.v_threshold).abs() < 0.05, "settled at {} mV", n.v);
    }

    #[test]
    fn brunel_wang_silent_without_input() {
        let mut n = BrunelWangNeuron::new();
        let spikes: i32 = (0..10_000).map(|_| n.step(0.0)).sum();
        assert_eq!(spikes, 0, "Must be silent without input");
    }

    #[test]
    fn brunel_wang_nmda_mg_block() {
        let n = BrunelWangNeuron::new();
        // At resting potential (-70 mV), Mg²⁺ block should be strong
        let block_rest = n.nmda_mg_block(-70.0);
        // At depolarised potential (0 mV), block should be weak
        let block_depol = n.nmda_mg_block(0.0);
        assert!(
            block_depol > block_rest,
            "Mg²⁺ block should weaken with depolarisation: rest={block_rest:.3} depol={block_depol:.3}"
        );
        // At -70 mV, block factor should be small (< 0.1)
        assert!(
            block_rest < 0.1,
            "Block at -70 mV should be < 0.1, got {block_rest:.3}"
        );
        // At 0 mV, block factor should be close to 1
        assert!(
            block_depol > 0.5,
            "Block at 0 mV should be > 0.5, got {block_depol:.3}"
        );
    }

    #[test]
    fn brunel_wang_full_step_nmda_drive() {
        // NMDA recurrent input should drive firing via positive feedback
        let mut n = BrunelWangNeuron::new();
        n.v = -55.0; // near threshold, Mg²⁺ block partially relieved
        let mut spikes = 0;
        for _ in 0..1000 {
            spikes += n.step_full(0.0, 0.0, 1000.0, 0.0); // pure NMDA drive
        }
        assert!(
            spikes > 0,
            "NMDA drive at depolarised V should cause spikes"
        );
    }

    #[test]
    fn brunel_wang_gaba_suppresses() {
        let mut with_gaba = BrunelWangNeuron::new();
        let mut no_gaba = BrunelWangNeuron::new();
        let mut spikes_gaba = 0;
        let mut spikes_no = 0;
        for _ in 0..5000 {
            spikes_gaba += with_gaba.step_full(8.0, 0.0, 0.0, 20.0); // GABA on
            spikes_no += no_gaba.step_full(8.0, 0.0, 0.0, 0.0);
        }
        assert!(
            spikes_no > spikes_gaba,
            "GABA should suppress: no_gaba={spikes_no}, with_gaba={spikes_gaba}"
        );
    }

    #[test]
    fn brunel_wang_refractory() {
        let mut n = BrunelWangNeuron::new();
        // An external AMPA gate of 40 crosses the threshold within 100 steps. The
        // search has an end, so a numeric fault fails instead of hanging.
        let spiked = (0..100).any(|_| n.step(40.0) == 1);
        assert!(spiked, "Must spike before the bounded drive window ends");
        // Immediately after spike, should be in refractory
        assert!(n.ref_remaining > 0.0, "Should be refractory after spike");
        // Should not spike during refractory
        assert_eq!(
            n.step(100.0),
            0,
            "Should not spike during refractory period"
        );
    }

    #[test]
    fn brunel_wang_reset() {
        let mut n = BrunelWangNeuron::new();
        for _ in 0..1000 {
            n.step(20.0);
        }
        n.reset();
        assert_eq!(n.v, n.v_rest);
        assert_eq!(n.ref_remaining, 0.0);
    }

    #[test]
    fn brunel_wang_voltage_bounded() {
        let mut n = BrunelWangNeuron::new();
        for _ in 0..10_000 {
            n.step(100.0);
        }
        assert!(n.v.is_finite(), "V must stay finite");
        // V should stay near v_reset during sustained spiking (refractory resets)
        assert!(
            n.v <= n.v_threshold,
            "V should be at or below threshold (reset clamp)"
        );
    }

    #[test]
    fn brunel_wang_nan_input() {
        let mut n = BrunelWangNeuron::new();
        n.step(f64::NAN);
        // NaN input → V becomes NaN. Check we don't panic.
    }

    #[test]
    fn brunel_wang_performance() {
        host_budget::assert_within(module_path!(), "brunel_wang_performance", || {
            let mut n = BrunelWangNeuron::new();
            for _ in 0..10_000 {
                std::hint::black_box(n.step(20.0));
            }
        });
    }
}
