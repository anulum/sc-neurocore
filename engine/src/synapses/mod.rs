// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Stochastic STDP Synapse

//! # Stochastic STDP Synapse
//!
//! Implements Spike-Timing-Dependent Plasticity (STDP) for stochastic bitstreams.
//! Optimized for on-chip adaptation.

#![deny(missing_docs)]

use crate::neuron::mask;

/// Parameters for the STDP rule.
#[derive(Clone, Copy, Debug)]
pub struct StdpParams {
    /// Pre-trace increment on a pre spike; its magnitude scales potentiation (fixed-point).
    pub a_plus: i16,
    /// Post-trace increment on a post spike; its magnitude scales depression (fixed-point).
    pub a_minus: i16,
    /// Trace decay factor per step: `trace * decay >> fraction` (fixed-point).
    pub decay: i16,
    /// Lower weight bound, applied by depression (fixed-point).
    pub w_min: i16,
    /// Upper weight bound, applied by potentiation (fixed-point).
    pub w_max: i16,
}

/// A synapse with STDP learning capability.
#[derive(Clone, Debug)]
pub struct StdpSynapse {
    /// Current weight value (fixed-point).
    pub weight: i16,
    /// Pre-synaptic trace.
    pub trace_pre: i16,
    /// Post-synaptic trace.
    pub trace_post: i16,
    /// Data width.
    pub data_width: u32,
    /// Fraction bits.
    pub fraction: u32,
}

impl StdpSynapse {
    /// Create a synapse with the given weight and fixed-point format and both traces at 0.
    pub fn new(initial_weight: i16, data_width: u32, fraction: u32) -> Self {
        Self {
            weight: initial_weight,
            trace_pre: 0,
            trace_post: 0,
            data_width,
            fraction,
        }
    }

    /// Update traces and weight based on pre and post spikes.
    ///
    /// This is a simplified, hardware-friendly STDP rule, in order:
    ///   - both traces decay: `trace = trace * decay >> fraction`;
    ///   - a pre spike adds `a_plus` to `trace_pre`, a post spike `a_minus` to `trace_post`;
    ///   - a post spike adds `(trace_pre * |a_plus|) >> fraction` to the weight, capped at
    ///     `w_max`; otherwise a pre spike subtracts `(trace_post * |a_minus|) >> fraction`,
    ///     floored at `w_min`. Simultaneous spikes therefore potentiate.
    ///
    /// Every result is masked to `data_width` bits.
    pub fn step(&mut self, pre_spike: bool, post_spike: bool, params: &StdpParams) {
        // 1. Decay traces
        self.trace_pre = mask(
            (self.trace_pre as i32 * params.decay as i32) >> self.fraction,
            self.data_width,
        );
        self.trace_post = mask(
            (self.trace_post as i32 * params.decay as i32) >> self.fraction,
            self.data_width,
        );

        // 2. Update traces
        if pre_spike {
            self.trace_pre = mask(
                self.trace_pre as i32 + params.a_plus as i32,
                self.data_width,
            );
        }
        if post_spike {
            self.trace_post = mask(
                self.trace_post as i32 + params.a_minus as i32,
                self.data_width,
            );
        }

        // 3. Update weight — mutually exclusive per timestep.
        // Simultaneous spikes → LTP (pre-before-post convention).
        if post_spike {
            let dw = (self.trace_pre as i32 * params.a_plus.abs() as i32) >> self.fraction;
            let new_w = (self.weight as i32 + dw).min(params.w_max as i32);
            self.weight = mask(new_w, self.data_width);
        } else if pre_spike {
            let dw = (self.trace_post as i32 * params.a_minus.abs() as i32) >> self.fraction;
            let new_w = (self.weight as i32 - dw).max(params.w_min as i32);
            self.weight = mask(new_w, self.data_width);
        }
    }
}

/// Reward-modulated STDP synapse.
///
/// Eligibility trace accumulates Hebbian coincidences; weight update
/// fires only when a global reward signal arrives.
/// Izhikevich, Cerebral Cortex 17(10), 2007.
#[derive(Clone, Debug)]
pub struct RewardStdpSynapse {
    /// Synaptic weight, kept within `[w_min, w_max]` by the reward update.
    pub weight: f64,
    /// Lower weight bound.
    pub w_min: f64,
    /// Upper weight bound.
    pub w_max: f64,
    /// Eligibility trace of recent pre/post coincidences.
    pub eligibility: f64,
    /// Per-step decay factor of the eligibility trace.
    pub trace_decay: f64,
    /// Eligibility removed by a pre spike without a post spike.
    pub anti_hebbian_scale: f64,
    /// Scale of the reward update.
    pub learning_rate: f64,
}

impl RewardStdpSynapse {
    /// Create a synapse with the given weight and bounds, no eligibility, trace decay 0.95,
    /// anti-Hebbian scale 0.5 and learning rate 0.01.
    pub fn new(w: f64, w_min: f64, w_max: f64) -> Self {
        Self {
            weight: w,
            w_min,
            w_max,
            eligibility: 0.0,
            trace_decay: 0.95,
            anti_hebbian_scale: 0.5,
            learning_rate: 0.01,
        }
    }

    /// Accumulate eligibility trace from pre/post spike coincidence.
    ///
    /// Pre and post together add 1, a pre spike alone subtracts `anti_hebbian_scale`, and a
    /// post spike alone adds nothing; the trace then decays by `trace_decay`.
    pub fn step(&mut self, pre: bool, post: bool) {
        if pre && post {
            self.eligibility += 1.0;
        } else if pre && !post {
            self.eligibility -= self.anti_hebbian_scale;
        }
        self.eligibility *= self.trace_decay;
    }

    /// Apply reward signal: weight += lr * reward * eligibility.
    pub fn apply_reward(&mut self, reward: f64) {
        let update = self.learning_rate * reward * self.eligibility;
        self.weight = (self.weight + update).clamp(self.w_min, self.w_max);
    }
}

/// Static synapse with excitatory/inhibitory polarity.
#[derive(Clone, Debug)]
pub struct StaticSynapse {
    /// Weight magnitude; `new` stores the absolute value.
    pub weight: f64,
    /// Polarity: a spike transmits `+weight` when true, `-weight` when false.
    pub is_excitatory: bool,
    /// Transmission delay in steps; `transmit` does not apply it.
    pub delay: u32,
}

impl StaticSynapse {
    /// Create a synapse of the given polarity with the weight's magnitude and no delay.
    pub fn new(weight: f64, is_excitatory: bool) -> Self {
        Self {
            weight: weight.abs(),
            is_excitatory,
            delay: 0,
        }
    }

    /// Compute post-synaptic current from pre-synaptic spike.
    pub fn transmit(&self, pre_spike: bool) -> f64 {
        if !pre_spike {
            return 0.0;
        }
        if self.is_excitatory {
            self.weight
        } else {
            -self.weight
        }
    }
}

/// Triplet STDP: considers timing of three spikes for more accurate
/// visual cortex plasticity modelling.
///
/// Extends pair-based STDP with a slow post-synaptic trace o2 that gates
/// potentiation and a slow pre-synaptic trace r2 that gates depression:
///
///   Δw⁺ = r1(t) · (A₂⁺ + A₃⁺ · o2(t-ε))   (pair and triplet LTP, on a post spike)
///   Δw⁻ = -o1(t) · (A₂⁻ + A₃⁻ · r2(t-ε))  (pair and triplet LTD, on a pre spike)
///
/// Reference: Pfister & Gerstner (2006) "Triplet of spikes in a model of
/// spike timing-dependent plasticity", J. Neuroscience 26(38).
#[derive(Clone, Debug)]
pub struct TripletStdpSynapse {
    /// Synaptic weight, kept within `[w_min, w_max]`.
    pub weight: f64,
    /// Lower weight bound.
    pub w_min: f64,
    /// Upper weight bound.
    pub w_max: f64,
    // Fast traces (pair-based).
    /// Fast pre-synaptic trace; a pre spike adds 1.
    pub r1: f64,
    /// Fast post-synaptic trace; a post spike adds 1.
    pub o1: f64,
    // Slow traces (triplet).
    /// Slow pre-synaptic trace; a pre spike adds 1.
    pub r2: f64,
    /// Slow post-synaptic trace; a post spike adds 1.
    pub o2: f64,
    // Time constants.
    /// Decay time constant of `r1` (ms).
    pub tau_plus: f64,
    /// Decay time constant of `o1` (ms).
    pub tau_minus: f64,
    /// Decay time constant of `r2` (ms).
    pub tau_x: f64,
    /// Decay time constant of `o2` (ms).
    pub tau_y: f64,
    // Amplitudes.
    /// Pair potentiation amplitude.
    pub a2_plus: f64,
    /// Pair depression amplitude.
    pub a2_minus: f64,
    /// Triplet potentiation amplitude, scaled by `o2`.
    pub a3_plus: f64,
    /// Triplet depression amplitude, scaled by `r2`.
    pub a3_minus: f64,
    /// Step (ms).
    pub dt: f64,
}

impl TripletStdpSynapse {
    /// Create a synapse with the given weight and bounds, empty traces, the time constants
    /// 16.8, 33.7, 101 and 125 ms, the amplitudes 5e-10, 7e-3, 6.2e-3 and 2.3e-4, and `dt` 1 ms.
    /// The constants are those of the full model with all-to-all interactions for visual cortex in
    /// Table 3 of Pfister & Gerstner.
    pub fn new(weight: f64, w_min: f64, w_max: f64) -> Self {
        Self {
            weight,
            w_min,
            w_max,
            r1: 0.0,
            o1: 0.0,
            r2: 0.0,
            o2: 0.0,
            tau_plus: 16.8,
            tau_minus: 33.7,
            tau_x: 101.0,
            tau_y: 125.0,
            a2_plus: 5e-10,
            a2_minus: 7.0e-3,
            a3_plus: 6.2e-3,
            a3_minus: 2.3e-4,
            dt: 1.0,
        }
    }

    /// Advance one step. The four traces decay exponentially. A post spike then adds the
    /// potentiation and a pre spike takes off the depression, both from the traces of the
    /// earlier steps, and the weight is clamped. Only then a pre spike adds 1 to `r1` and
    /// `r2`, and a post spike adds 1 to `o1` and `o2`, so two spikes of one step are no pair.
    pub fn step(&mut self, pre_spike: bool, post_spike: bool) {
        // Decay all traces.
        self.r1 *= (-self.dt / self.tau_plus).exp();
        self.o1 *= (-self.dt / self.tau_minus).exp();
        self.r2 *= (-self.dt / self.tau_x).exp();
        self.o2 *= (-self.dt / self.tau_y).exp();

        let mut weight = self.weight;
        if post_spike {
            // LTP: potentiation gated by slow post-trace.
            weight += self.r1 * (self.a2_plus + self.a3_plus * self.o2);
        }
        if pre_spike {
            // LTD: depression gated by slow pre-trace.
            weight -= self.o1 * (self.a2_minus + self.a3_minus * self.r2);
        }
        self.weight = weight.clamp(self.w_min, self.w_max);

        if pre_spike {
            self.r1 += 1.0;
            self.r2 += 1.0;
        }
        if post_spike {
            self.o1 += 1.0;
            self.o2 += 1.0;
        }
    }
}

/// Short-term plasticity (STP): facilitation and depression.
///
/// Tsodyks-Markram model of use-dependent synaptic dynamics on ms-to-s timescale.
///
///   dx/dt = (1 - x) / τ_d - u · x · δ(t_spike)
///   du/dt = (U - u) / τ_f + U · (1 - u) · δ(t_spike)
///   PSC = A · u · x · δ(t_spike)
///
/// x: available resources (depression), u: release probability (facilitation).
///
/// Reference: Tsodyks & Markram (1997), Markram et al. (1998).
#[derive(Clone, Debug)]
pub struct ShortTermPlasticitySynapse {
    /// Available resources, floored at 0 after a spike.
    pub x: f64,
    /// Release probability.
    pub u: f64,
    /// Baseline release probability `U`: the rest value of `u` and its jump scale.
    pub u_base: f64,
    /// Recovery time constant of `x` (ms).
    pub tau_d: f64,
    /// Relaxation time constant of `u` towards `u_base` (ms).
    pub tau_f: f64,
    /// Scale `A` of the post-synaptic current.
    pub amplitude: f64,
    /// Step (ms).
    pub dt: f64,
}

impl ShortTermPlasticitySynapse {
    /// Depressing synapse (default).
    pub fn new_depressing() -> Self {
        Self {
            x: 1.0,
            u: 0.5,
            u_base: 0.5,
            tau_d: 200.0,
            tau_f: 20.0,
            amplitude: 1.0,
            dt: 1.0,
        }
    }

    /// Facilitating synapse.
    pub fn new_facilitating() -> Self {
        Self {
            x: 1.0,
            u: 0.1,
            u_base: 0.1,
            tau_d: 50.0,
            tau_f: 500.0,
            amplitude: 1.0,
            dt: 1.0,
        }
    }

    /// Step: returns post-synaptic current.
    ///
    /// `x` and `u` follow the exact solution of their equations. A spike then raises `u` by
    /// `u_base (1 - u)`, returns `amplitude u x` from the raised `u` and the undepleted
    /// `x`, and depletes `x` by `u x`, floored at 0; without a spike the step returns 0.
    pub fn step(&mut self, pre_spike: bool) -> f64 {
        // Recover between spikes.
        self.x = 1.0 - (1.0 - self.x) * (-self.dt / self.tau_d).exp();
        self.u = self.u_base + (self.u - self.u_base) * (-self.dt / self.tau_f).exp();

        if pre_spike {
            // Facilitation: increase release probability.
            self.u += self.u_base * (1.0 - self.u);
            // Compute PSC before depression.
            let psc = self.amplitude * self.u * self.x;
            // Depression: consume resources.
            self.x -= self.u * self.x;
            self.x = self.x.max(0.0);
            psc
        } else {
            0.0
        }
    }

    /// Restore full resources (`x = 1`) and the baseline release probability; the parameters
    /// are kept.
    pub fn reset(&mut self) {
        self.x = 1.0;
        self.u = self.u_base;
    }
}

/// Dopamine-gated STDP: learning rate modulated by global reward signal.
///
/// Standard STDP with an eligibility trace gated by dopamine concentration.
/// Weight updates only occur when dopamine is present:
///
///   dw/dt = DA(t) · e(t)
///   de/dt = -e/τ_e + STDP(Δt) · δ(t_spike)
///   dDA/dt = -DA/τ_DA + reward(t)
///
/// Reference: Izhikevich (2007) "Solving the distal reward problem through
/// linkage of STDP and dopamine signaling", Cerebral Cortex 17(10).
#[derive(Clone, Debug)]
pub struct DopamineStdpSynapse {
    /// Synaptic weight, kept within `[w_min, w_max]`.
    pub weight: f64,
    /// Lower weight bound.
    pub w_min: f64,
    /// Upper weight bound.
    pub w_max: f64,
    /// Eligibility trace `e` of the STDP coincidences.
    pub eligibility: f64,
    /// Dopamine level `DA`, driven by the reward.
    pub dopamine: f64,
    /// Pre-synaptic spike trace; a pre spike adds 1.
    pub trace_pre: f64,
    /// Post-synaptic spike trace; a post spike adds 1.
    pub trace_post: f64,
    /// Decay time constant of the eligibility trace (ms).
    pub tau_e: f64,
    /// Decay time constant of the dopamine level (ms).
    pub tau_da: f64,
    /// Decay time constant of `trace_pre` (ms).
    pub tau_pre: f64,
    /// Decay time constant of `trace_post` (ms).
    pub tau_post: f64,
    /// Eligibility added per unit of `trace_pre` at a post spike.
    pub a_plus: f64,
    /// Eligibility added per unit of `trace_post` at a pre spike (negative: depression).
    pub a_minus: f64,
    /// Learning rate of the dopamine-gated update.
    pub lr: f64,
    /// Step (ms).
    pub dt: f64,
}

impl DopamineStdpSynapse {
    /// Create a synapse with the given weight and bounds, empty traces and no dopamine, and the
    /// default constants (`tau_e` 1000, `tau_da` 200, both spike traces 20 ms, `a_plus` 1,
    /// `a_minus` -1, `lr` 0.001, `dt` 1 ms).
    pub fn new(weight: f64, w_min: f64, w_max: f64) -> Self {
        Self {
            weight,
            w_min,
            w_max,
            eligibility: 0.0,
            dopamine: 0.0,
            trace_pre: 0.0,
            trace_post: 0.0,
            tau_e: 1000.0,
            tau_da: 200.0,
            tau_pre: 20.0,
            tau_post: 20.0,
            a_plus: 1.0,
            a_minus: -1.0,
            lr: 0.001,
            dt: 1.0,
        }
    }

    /// Advance one step with the given reward.
    ///
    /// The spike traces and the eligibility decay exponentially, and the dopamine follows the
    /// exact solution of `-DA / tau_da + reward` for a constant reward. A pre spike adds `a_minus * trace_post` to the
    /// eligibility and 1 to `trace_pre`; a post spike then adds `a_plus * trace_pre` and 1 to
    /// `trace_post`. Every step, spike or not, adds `lr * DA * e * dt` to the weight, which is
    /// then clamped.
    pub fn step(&mut self, pre_spike: bool, post_spike: bool, reward: f64) {
        // Decay traces.
        self.trace_pre *= (-self.dt / self.tau_pre).exp();
        self.trace_post *= (-self.dt / self.tau_post).exp();
        self.eligibility *= (-self.dt / self.tau_e).exp();
        let kept = (-self.dt / self.tau_da).exp();
        self.dopamine = self.dopamine * kept + reward * self.tau_da * (1.0 - kept);

        if pre_spike {
            // LTD from accumulated post-trace.
            self.eligibility += self.a_minus * self.trace_post;
            self.trace_pre += 1.0;
        }
        if post_spike {
            // LTP from accumulated pre-trace.
            self.eligibility += self.a_plus * self.trace_pre;
            self.trace_post += 1.0;
        }

        // Dopamine-gated weight update.
        let dw = self.lr * self.dopamine * self.eligibility * self.dt;
        self.weight = (self.weight + dw).clamp(self.w_min, self.w_max);
    }

    /// Clear the eligibility, the dopamine and both spike traces; the weight and parameters
    /// are kept.
    pub fn reset(&mut self) {
        self.eligibility = 0.0;
        self.dopamine = 0.0;
        self.trace_pre = 0.0;
        self.trace_post = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_params() -> StdpParams {
        StdpParams {
            a_plus: 64,  // 0.25 in Q8.8
            a_minus: 48, // 0.1875 in Q8.8
            decay: 230,  // ~0.90 in Q8.8
            w_min: 0,
            w_max: 255,
        }
    }

    #[test]
    fn potentiation_increases_weight() {
        let mut syn = StdpSynapse::new(128, 16, 8);
        let params = default_params();
        // Multiple pre spikes to build trace
        for _ in 0..5 {
            syn.step(true, false, &params);
        }
        let w_before = syn.weight;
        // Post spike triggers LTP via accumulated pre-trace
        syn.step(false, true, &params);
        assert!(syn.weight > w_before, "LTP must increase weight");
    }

    #[test]
    fn depression_decreases_weight() {
        let mut syn = StdpSynapse::new(128, 16, 8);
        let params = default_params();
        // Multiple post spikes to build trace
        for _ in 0..5 {
            syn.step(false, true, &params);
        }
        let w_before = syn.weight;
        // Pre spike triggers LTD via accumulated post-trace
        syn.step(true, false, &params);
        assert!(syn.weight < w_before, "LTD must decrease weight");
    }

    // ── RewardStdpSynapse tests ─────────────────────────────────

    #[test]
    fn rstdp_positive_reward_potentiates() {
        let mut syn = RewardStdpSynapse::new(0.5, 0.0, 1.0);
        for _ in 0..10 {
            syn.step(true, true);
        }
        let w_before = syn.weight;
        syn.apply_reward(1.0);
        assert!(syn.weight > w_before);
    }

    #[test]
    fn rstdp_negative_reward_depresses() {
        let mut syn = RewardStdpSynapse::new(0.5, 0.0, 1.0);
        for _ in 0..10 {
            syn.step(true, true);
        }
        let w_before = syn.weight;
        syn.apply_reward(-1.0);
        assert!(syn.weight < w_before);
    }

    #[test]
    fn rstdp_weight_bounded() {
        let mut syn = RewardStdpSynapse::new(0.5, 0.0, 1.0);
        for _ in 0..100 {
            syn.step(true, true);
            syn.apply_reward(10.0);
        }
        assert!(syn.weight <= 1.0);
        assert!(syn.weight >= 0.0);
    }

    // ── StaticSynapse tests ───────────────────────────────────────

    #[test]
    fn static_excitatory() {
        let syn = StaticSynapse::new(0.5, true);
        assert!((syn.transmit(true) - 0.5).abs() < 1e-12);
        assert!((syn.transmit(false)).abs() < 1e-12);
    }

    #[test]
    fn static_inhibitory() {
        let syn = StaticSynapse::new(0.5, false);
        assert!((syn.transmit(true) + 0.5).abs() < 1e-12);
    }

    #[test]
    fn weight_stays_in_bounds() {
        let mut syn = StdpSynapse::new(0, 16, 8);
        let params = default_params();
        for _ in 0..200 {
            syn.step(true, false, &params);
        }
        assert!(syn.weight >= params.w_min, "weight below w_min");
        assert!(syn.weight <= params.w_max, "weight above w_max");

        let mut syn2 = StdpSynapse::new(255, 16, 8);
        for _ in 0..200 {
            syn2.step(false, true, &params);
        }
        assert!(syn2.weight >= params.w_min);
        assert!(syn2.weight <= params.w_max);
    }

    // ── TripletStdpSynapse tests ────────────────────────────────

    #[test]
    fn triplet_ltp_pre_then_post() {
        let mut syn = TripletStdpSynapse::new(0.5, 0.0, 1.0);
        syn.step(true, false); // pre
        syn.step(false, true); // post → LTP
        assert!(syn.weight > 0.5, "Pre-then-post must potentiate");
    }

    #[test]
    fn triplet_ltd_post_then_pre() {
        let mut syn = TripletStdpSynapse::new(0.5, 0.0, 1.0);
        syn.step(false, true); // post
        syn.step(true, false); // pre → LTD
        assert!(syn.weight < 0.5, "Post-then-pre must depress");
    }

    #[test]
    fn triplet_spikes_of_one_step_are_no_pair() {
        let mut both = TripletStdpSynapse::new(0.5, 0.0, 1.0);
        both.step(false, true);
        for _ in 0..500 {
            both.step(false, false);
        }
        // The depression reads what is left of the first spike, the potentiation finds no pre spike.
        let left = (-501.0 / both.tau_minus).exp() * both.a2_minus;
        both.step(true, true);
        assert!((0.5 - both.weight - left).abs() < 1e-12);
        assert_eq!((both.r1, both.r2), (1.0, 1.0));
    }

    #[test]
    fn triplet_bounded() {
        let mut syn = TripletStdpSynapse::new(0.5, 0.0, 1.0);
        for _ in 0..1000 {
            syn.step(true, true);
        }
        assert!(syn.weight >= 0.0 && syn.weight <= 1.0);
    }

    #[test]
    fn triplet_slow_trace_enhances() {
        // With o2 (slow post trace) pre-loaded, LTP should be stronger.
        let mut syn1 = TripletStdpSynapse::new(0.5, 0.0, 1.0);
        let mut syn2 = TripletStdpSynapse::new(0.5, 0.0, 1.0);
        // syn2 gets extra post spikes to build o2 (slow trace).
        for _ in 0..5 {
            syn2.step(false, true);
        }
        // Let fast traces (r1, o1) decay away while o2 (slow, tau_y=125) persists.
        for _ in 0..200 {
            syn2.step(false, false);
        }
        // Both start from same weight.
        syn1.weight = 0.5;
        syn2.weight = 0.5;
        // Single pre→post pair on both.
        syn1.step(true, false);
        syn1.step(false, true);
        syn2.step(true, false);
        syn2.step(false, true);
        // syn2 should get stronger LTP due to a3_plus * o2 contribution.
        assert!(
            syn2.weight >= syn1.weight,
            "Triplet o2 trace should enhance LTP: syn2={:.6} >= syn1={:.6}",
            syn2.weight,
            syn1.weight
        );
    }

    // ── ShortTermPlasticitySynapse tests ────────────────────────

    #[test]
    fn stp_depressing_decreases_psc() {
        let mut syn = ShortTermPlasticitySynapse::new_depressing();
        let psc1 = syn.step(true);
        let psc2 = syn.step(true);
        assert!(
            psc2 < psc1,
            "Depression: 2nd PSC < 1st: {psc2:.4} < {psc1:.4}"
        );
    }

    #[test]
    fn stp_facilitating_increases_psc() {
        let mut syn = ShortTermPlasticitySynapse::new_facilitating();
        let psc1 = syn.step(true);
        let psc2 = syn.step(true);
        assert!(
            psc2 > psc1,
            "Facilitation: 2nd PSC > 1st: {psc2:.4} > {psc1:.4}"
        );
    }

    #[test]
    fn stp_recovers_after_silence() {
        let mut syn = ShortTermPlasticitySynapse::new_depressing();
        syn.step(true);
        syn.step(true);
        let depleted = syn.step(true);
        // Wait for recovery.
        for _ in 0..500 {
            syn.step(false);
        }
        let recovered = syn.step(true);
        assert!(
            recovered > depleted,
            "Recovery: {recovered:.4} > {depleted:.4}"
        );
    }

    #[test]
    fn stp_no_spike_no_current() {
        let mut syn = ShortTermPlasticitySynapse::new_depressing();
        assert_eq!(syn.step(false), 0.0);
    }

    #[test]
    fn stp_state_stays_in_range_for_a_step_far_above_both_time_constants() {
        let mut syn = ShortTermPlasticitySynapse::new_facilitating();
        syn.dt = 5000.0;
        for spike in [true, true, false, true, false] {
            let psc = syn.step(spike);
            assert!((0.0..=1.0).contains(&syn.x) && (0.0..=1.0).contains(&syn.u));
            assert!((0.0..=1.0).contains(&psc));
        }
        assert!((syn.x - 1.0).abs() < 1e-12 && (syn.u - syn.u_base).abs() < 1e-4);
    }

    #[test]
    fn stp_recovery_does_not_depend_on_the_step() {
        let mut coarse = ShortTermPlasticitySynapse::new_depressing();
        let mut fine = coarse.clone();
        coarse.step(true);
        fine.step(true);
        coarse.dt = 64.0;
        coarse.step(false);
        for _ in 0..64 {
            fine.step(false);
        }
        assert!((coarse.x - fine.x).abs() < 1e-12 && (coarse.u - fine.u).abs() < 1e-12);
    }

    // ── DopamineStdpSynapse tests ──────────────────────────────

    #[test]
    fn da_stdp_dopamine_follows_the_closed_form_for_a_constant_reward() {
        let mut coarse = DopamineStdpSynapse::new(0.5, 0.0, 1.0);
        let mut fine = coarse.clone();
        coarse.dt = 1000.0;
        coarse.step(false, false, 0.25);
        for _ in 0..1000 {
            fine.step(false, false, 0.25);
        }
        let expected = 0.25 * 200.0 * (1.0 - (-5.0_f64).exp());
        assert!((coarse.dopamine - expected).abs() < 1e-9);
        assert!((fine.dopamine - expected).abs() < 1e-9);
        coarse.step(false, false, 0.0);
        assert!(coarse.dopamine > 0.0 && coarse.dopamine < expected * 0.01);
    }

    #[test]
    fn da_stdp_reward_potentiates() {
        let mut syn = DopamineStdpSynapse::new(0.5, 0.0, 1.0);
        // Build eligibility: pre→post.
        for _ in 0..20 {
            syn.step(true, false, 0.0);
            syn.step(false, true, 0.0);
        }
        let w_before = syn.weight;
        // Deliver reward.
        for _ in 0..100 {
            syn.step(false, false, 1.0);
        }
        assert!(
            syn.weight > w_before,
            "Reward should potentiate: {:.4} > {:.4}",
            syn.weight,
            w_before
        );
    }

    #[test]
    fn da_stdp_no_reward_no_change() {
        let mut syn = DopamineStdpSynapse::new(0.5, 0.0, 1.0);
        // Build eligibility but no reward.
        for _ in 0..100 {
            syn.step(true, false, 0.0);
            syn.step(false, true, 0.0);
        }
        // Weight might change slightly due to e*DA ≈ 0 (DA decays to 0).
        assert!(
            (syn.weight - 0.5).abs() < 0.01,
            "Without reward, weight should stay near initial: {:.4}",
            syn.weight
        );
    }

    #[test]
    fn da_stdp_bounded() {
        let mut syn = DopamineStdpSynapse::new(0.5, 0.0, 1.0);
        for _ in 0..1000 {
            syn.step(true, true, 10.0);
        }
        assert!(syn.weight >= 0.0 && syn.weight <= 1.0);
    }
}
