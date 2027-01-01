// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Autonomous Learning Engine
// Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)

//! # Autonomous Learning Engine
//!
//! Multi-rule online plasticity engine with C-FFI surface.
//! Implements STDP, R-STDP (reward-modulated), BCM metaplasticity, and
//! the original ELIGENT (eligibility-trace + intrinsic adaptation) rule.
//!
//! All rules implement the [`PlasticityRule`] trait, enabling uniform
//! All rules implement the [`PlasticityRule`] trait, enabling uniform
//! dispatch from Python, Go, and C consumers via opaque pointers.
//!
//! An exported function without a value answers with a status ([`STATUS_DONE`] and the others).
//! A panic inside one does not end the calling process: an object that the call was changing then
//! answers every further call with [`STATUS_PANICKED`] until it is reset, and can be destroyed.

// Checking the shared wgpu queue for Send and Sync traverses deeply nested backend types.
#![recursion_limit = "256"]

use rayon::prelude::*;

mod border;
mod state_codec;
pub mod wgpu_backend;
use border::{are_flags, contained};
pub use border::{Held, STATUS_DONE, STATUS_PANICKED, STATUS_REFUSED, STATUS_UNAVAILABLE};
use state_codec::RuleState;
use wgpu_backend::WgpuRuleLayer;

// ---------------------------------------------------------------------------
// Trait: PlasticityRule
// ---------------------------------------------------------------------------

/// Common interface for all online plasticity rules.
pub trait PlasticityRule: Send + Sync {
    /// Advance one timestep.
    ///
    /// * `pre_spike`  — presynaptic spike occurred this timestep
    /// * `post_spike` — postsynaptic spike occurred this timestep
    /// * `reward`     — global reward/neuromodulatory signal (ignored by unsupervised rules)
    fn step(&mut self, pre_spike: bool, post_spike: bool, reward: f32, dt: f32);

    /// Reset internal state (traces, accumulators) without changing learned weights.
    fn reset(&mut self);

    /// Current weight value.
    fn weight(&self) -> f32;

    /// Rule identifier for FFI dispatch.
    fn rule_id(&self) -> u32;

    /// Get internal state (for persistence). Returns contiguous float representation.
    fn get_state(&self) -> Vec<f32> {
        vec![]
    }

    /// Number of state floats serialised by the legacy v1 checkpoint format.
    fn legacy_v1_state_len(&self) -> usize {
        self.get_state().len()
    }

    /// Restore internal state.
    fn set_state(&mut self, _state: &[f32]) {}
}

// ---------------------------------------------------------------------------
// Rule 0: ELIGENT (Eligibility + Intrinsic Adaptation)
// ---------------------------------------------------------------------------

/// Eligibility-trace and intrinsic-homeostasis plasticity rule.
///
/// The neuron adjusts its firing threshold toward a target rate (homeostasis)
/// while an eligibility trace modulated by global reward drives synaptic weight change.
/// `sum_weights` tracks the local synaptic weight sum (or an explicit neuron fan-in
/// total updated via [`normalize_eligent_fan_in`]) and enforces an upper ceiling at
/// `target_sum_weights` without collapsing sub-ceiling weights to `target_sum_weights`.
///
/// References:
/// - Turrigiano, Cold Spring Harb Perspect Biol 4:a005736, 2012 (homeostasis)
/// - Izhikevich, Cerebral Cortex 17(10), 2007 (reward-modulated eligibility)
#[repr(C)]
pub struct EligentRule {
    pub threshold: f32,
    pub target_rate: f32,
    pub eta_intrinsic: f32,
    pub eligibility_trace: f32,
    pub tau_e: f32,
    pub weight: f32,
    pub sum_weights: f32,
    pub target_sum_weights: f32,
}

/// Normalise a neuron's incoming ELIGENT fan-in synapses against `target_sum_weights`.
///
/// Preserves relative synaptic ratios when the total fan-in weight exceeds
/// `target_sum_weights` and updates each synapse's tracked `sum_weights` and
/// `target_sum_weights` fields. Sub-ceiling totals keep their learned weights intact.
pub fn normalize_eligent_fan_in(synapses: &mut [EligentRule], target_sum_weights: f32) {
    if synapses.is_empty() || !target_sum_weights.is_finite() || target_sum_weights < 0.0 {
        return;
    }
    let total: f32 = synapses.iter().map(|synapse| synapse.weight.max(0.0)).sum();
    if target_sum_weights > 0.0 && total > target_sum_weights {
        let scale = target_sum_weights / total;
        for synapse in synapses.iter_mut() {
            synapse.weight = (synapse.weight.max(0.0) * scale).clamp(0.0, 1.0);
            synapse.sum_weights = target_sum_weights;
            synapse.target_sum_weights = target_sum_weights;
        }
    } else {
        for synapse in synapses.iter_mut() {
            synapse.weight = synapse.weight.clamp(0.0, 1.0);
            synapse.sum_weights = total;
            synapse.target_sum_weights = target_sum_weights;
        }
    }
}

impl PlasticityRule for EligentRule {
    fn step(&mut self, pre_spike: bool, post_spike: bool, reward: f32, dt: f32) {
        let current_rate = if post_spike { 1.0 } else { 0.0 };
        self.threshold += self.eta_intrinsic * (current_rate - self.target_rate) * dt;

        if pre_spike {
            self.eligibility_trace += 1.0;
        }
        self.eligibility_trace =
            (self.eligibility_trace * (-dt / self.tau_e).exp()).clamp(-100.0, 100.0);
        let delta = self.eligibility_trace * reward;
        let raw_weight = (self.weight + delta).max(0.0);
        let effective_delta = raw_weight - self.weight;
        self.weight = raw_weight;
        self.sum_weights = (self.sum_weights + effective_delta).max(self.weight);

        if self.target_sum_weights > 0.0 && self.sum_weights > self.target_sum_weights {
            let scale = self.target_sum_weights / self.sum_weights;
            self.weight *= scale;
            self.sum_weights = self.target_sum_weights;
        }
        self.weight = self.weight.clamp(0.0, 1.0);
    }

    fn reset(&mut self) {
        self.eligibility_trace = 0.0;
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn rule_id(&self) -> u32 {
        0
    }

    fn get_state(&self) -> Vec<f32> {
        vec![
            self.weight,
            self.threshold,
            self.eligibility_trace,
            self.sum_weights,
        ]
    }

    fn legacy_v1_state_len(&self) -> usize {
        3
    }

    fn set_state(&mut self, state: &[f32]) {
        if state.len() >= 3 {
            self.weight = state[0];
            self.threshold = state[1];
            self.eligibility_trace = state[2];
            self.sum_weights = if state.len() >= 4 {
                state[3].max(0.0)
            } else {
                self.weight.max(0.0)
            };
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 1: STDP (Spike-Timing Dependent Plasticity)
// ---------------------------------------------------------------------------

/// Classic pair-based STDP with exponential time windows.
///
/// Δw = A_+ * exp(-Δt / τ_+) for pre-before-post (LTP)
/// Δw = -A_- * exp(Δt / τ_-)  for post-before-pre (LTD)
///
/// Reference: Bi & Poo, J. Neurosci. 18(24):10464-10472, 1998.
pub struct StdpRule {
    pub weight: f32,
    pub a_plus: f32,
    pub a_minus: f32,
    pub tau_plus: f32,
    pub tau_minus: f32,
    pub w_min: f32,
    pub w_max: f32,
    pre_trace: f32,
    post_trace: f32,
}

impl StdpRule {
    pub fn new(weight: f32, a_plus: f32, a_minus: f32, tau_plus: f32, tau_minus: f32) -> Self {
        Self {
            weight,
            a_plus,
            a_minus,
            tau_plus,
            tau_minus,
            w_min: 0.0,
            w_max: 1.0,
            pre_trace: 0.0,
            post_trace: 0.0,
        }
    }
}

impl PlasticityRule for StdpRule {
    fn step(&mut self, pre_spike: bool, post_spike: bool, _reward: f32, dt: f32) {
        // Decay traces
        self.pre_trace *= (-dt / self.tau_plus).exp();
        self.post_trace *= (-dt / self.tau_minus).exp();

        // Pre-before-post: LTP (potentiation)
        if post_spike {
            self.weight += self.a_plus * self.pre_trace;
        }
        // Post-before-pre: LTD (depression)
        if pre_spike {
            self.weight -= self.a_minus * self.post_trace;
        }

        // Update traces
        if pre_spike {
            self.pre_trace += 1.0;
        }
        if post_spike {
            self.post_trace += 1.0;
        }

        self.weight = self.weight.clamp(self.w_min, self.w_max);
    }

    fn reset(&mut self) {
        self.pre_trace = 0.0;
        self.post_trace = 0.0;
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn rule_id(&self) -> u32 {
        1
    }

    fn get_state(&self) -> Vec<f32> {
        vec![self.weight, self.pre_trace, self.post_trace]
    }

    fn set_state(&mut self, state: &[f32]) {
        if state.len() >= 3 {
            self.weight = state[0];
            self.pre_trace = state[1];
            self.post_trace = state[2];
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 2: R-STDP (Reward-Modulated STDP)
// ---------------------------------------------------------------------------

/// STDP with reward-modulated eligibility trace.
///
/// The STDP-computed Δw is not applied immediately but accumulated into an
/// eligibility trace. Actual weight change = eligibility × reward.
///
/// Reference: Izhikevich, Cerebral Cortex 17(10), 2007.
pub struct RewardStdpRule {
    pub weight: f32,
    pub a_plus: f32,
    pub a_minus: f32,
    pub tau_plus: f32,
    pub tau_minus: f32,
    pub tau_e: f32,
    pub w_min: f32,
    pub w_max: f32,
    pre_trace: f32,
    post_trace: f32,
    eligibility: f32,
}

impl RewardStdpRule {
    pub fn new(
        weight: f32,
        a_plus: f32,
        a_minus: f32,
        tau_plus: f32,
        tau_minus: f32,
        tau_e: f32,
    ) -> Self {
        Self {
            weight,
            a_plus,
            a_minus,
            tau_plus,
            tau_minus,
            tau_e,
            w_min: 0.0,
            w_max: 1.0,
            pre_trace: 0.0,
            post_trace: 0.0,
            eligibility: 0.0,
        }
    }
}

impl PlasticityRule for RewardStdpRule {
    fn step(&mut self, pre_spike: bool, post_spike: bool, reward: f32, dt: f32) {
        self.pre_trace *= (-dt / self.tau_plus).exp();
        self.post_trace *= (-dt / self.tau_minus).exp();

        // Accumulate STDP signal into eligibility trace
        if post_spike {
            self.eligibility += self.a_plus * self.pre_trace;
        }
        if pre_spike {
            self.eligibility -= self.a_minus * self.post_trace;
        }

        // Decay eligibility
        self.eligibility = (self.eligibility * (-dt / self.tau_e).exp()).clamp(-100.0, 100.0);

        // Reward-gated weight update
        self.weight += self.eligibility * reward;
        self.weight = self.weight.clamp(self.w_min, self.w_max);

        if pre_spike {
            self.pre_trace += 1.0;
        }
        if post_spike {
            self.post_trace += 1.0;
        }
    }

    fn reset(&mut self) {
        self.pre_trace = 0.0;
        self.post_trace = 0.0;
        self.eligibility = 0.0;
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn rule_id(&self) -> u32 {
        2
    }

    fn get_state(&self) -> Vec<f32> {
        vec![
            self.weight,
            self.pre_trace,
            self.post_trace,
            self.eligibility,
        ]
    }

    fn set_state(&mut self, state: &[f32]) {
        if state.len() >= 4 {
            self.weight = state[0];
            self.pre_trace = state[1];
            self.post_trace = state[2];
            self.eligibility = state[3];
        }
    }
}

// ---------------------------------------------------------------------------
// Bounded fixed-point O(1) online learning rule
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnlineO1Config {
    pub weight_bits: u8,
    pub trace_bits: u8,
    pub reward_bits: u8,
    pub learning_shift: u8,
    pub trace_decay_shift: u8,
}

impl OnlineO1Config {
    pub fn new(
        weight_bits: u8,
        trace_bits: u8,
        reward_bits: u8,
        learning_shift: u8,
        trace_decay_shift: u8,
    ) -> Result<Self, &'static str> {
        if weight_bits == 0 || weight_bits > 31 {
            return Err("weight_bits must be in 1..=31");
        }
        if !(2..=30).contains(&trace_bits) {
            return Err("trace_bits must be in 2..=30");
        }
        if reward_bits == 0 || reward_bits > 30 {
            return Err("reward_bits must be in 1..=30");
        }
        if learning_shift > 30 {
            return Err("learning_shift must be <= 30");
        }
        if trace_decay_shift > 30 {
            return Err("trace_decay_shift must be <= 30");
        }
        Ok(Self {
            weight_bits,
            trace_bits,
            reward_bits,
            learning_shift,
            trace_decay_shift,
        })
    }

    pub fn max_weight(&self) -> u32 {
        (1_u32 << self.weight_bits) - 1
    }

    pub fn max_trace(&self) -> u32 {
        (1_u32 << self.trace_bits) - 1
    }

    pub fn min_eligibility(&self) -> i32 {
        -(1_i32 << (self.trace_bits - 1))
    }

    pub fn max_eligibility(&self) -> i32 {
        (1_i32 << (self.trace_bits - 1)) - 1
    }

    pub fn min_reward(&self) -> i32 {
        -(1_i32 << (self.reward_bits - 1))
    }

    pub fn max_reward(&self) -> i32 {
        (1_i32 << (self.reward_bits - 1)) - 1
    }

    pub fn per_synapse_state_bits(&self) -> u32 {
        self.weight_bits as u32 + 3 * self.trace_bits as u32
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OnlineO1Snapshot {
    pub weight: u32,
    pub pre_trace: u32,
    pub post_trace: u32,
    pub eligibility: i32,
}

pub struct OnlineO1Synapse {
    pub config: OnlineO1Config,
    pub weight: u32,
    pub pre_trace: u32,
    pub post_trace: u32,
    pub eligibility: i32,
}

impl OnlineO1Synapse {
    pub fn new(config: OnlineO1Config, initial_weight: u32) -> Result<Self, &'static str> {
        Ok(Self {
            config,
            weight: initial_weight.min(config.max_weight()),
            pre_trace: 0,
            post_trace: 0,
            eligibility: 0,
        })
    }

    pub fn snapshot(&self) -> OnlineO1Snapshot {
        OnlineO1Snapshot {
            weight: self.weight,
            pre_trace: self.pre_trace,
            post_trace: self.post_trace,
            eligibility: self.eligibility,
        }
    }

    pub fn step(&mut self, pre_spike: bool, post_spike: bool, reward: i32) -> OnlineO1Snapshot {
        let reward = reward.clamp(self.config.min_reward(), self.config.max_reward());
        let previous_pre_trace = self.pre_trace;
        let previous_post_trace = self.post_trace;

        self.pre_trace = decay_unsigned(
            self.pre_trace,
            self.config.trace_decay_shift,
            self.config.max_trace(),
        );
        self.post_trace = decay_unsigned(
            self.post_trace,
            self.config.trace_decay_shift,
            self.config.max_trace(),
        );
        if pre_spike {
            self.pre_trace = self.config.max_trace();
        }
        if post_spike {
            self.post_trace = self.config.max_trace();
        }

        let decayed_eligibility = decay_signed(self.eligibility, self.config.trace_decay_shift);
        let potentiation = if post_spike {
            if pre_spike {
                self.config.max_trace() as i32
            } else {
                previous_pre_trace as i32
            }
        } else {
            0
        };
        let depression = if pre_spike {
            previous_post_trace as i32
        } else {
            0
        };
        self.eligibility = (decayed_eligibility + potentiation - depression)
            .clamp(self.config.min_eligibility(), self.config.max_eligibility());

        let weight_delta = (reward as i64 * self.eligibility as i64) >> self.config.learning_shift;
        self.weight =
            (self.weight as i64 + weight_delta).clamp(0, self.config.max_weight() as i64) as u32;
        self.snapshot()
    }

    pub fn per_synapse_state_bits(&self) -> u32 {
        self.config.per_synapse_state_bits()
    }
}

/// Takes the share 2^-shift off a trace, at least one until it is zero; none for shift 0.
fn decay_unsigned(value: u32, shift: u8, max_value: u32) -> u32 {
    if shift == 0 {
        return value.min(max_value);
    }
    value.saturating_sub((value >> shift).max(1)).min(max_value)
}

/// Does the same with the magnitude of a signed trace.
fn decay_signed(value: i32, shift: u8) -> i32 {
    let magnitude = decay_unsigned(value.unsigned_abs(), shift, i32::MAX as u32) as i32;
    if value < 0 {
        -magnitude
    } else {
        magnitude
    }
}

// ---------------------------------------------------------------------------
// Rule 3: BCM (Bienenstock-Cooper-Munro) Metaplasticity
// ---------------------------------------------------------------------------

/// BCM rule with sliding threshold.
///
/// The modification threshold θ_m slides as a function of the postsynaptic
/// neuron's recent activity, implementing metaplasticity. This prevents
/// runaway excitation/depression.
///
/// Δw = η * y * (y - θ_m) * x
/// dθ_m/dt = (y² - θ_m) / τ_θ
///
/// Reference: Bienenstock, Cooper, Munro, J. Neurosci. 2(1):32-48, 1982.
pub struct BcmRule {
    pub weight: f32,
    pub eta: f32,
    pub tau_theta: f32,
    pub w_min: f32,
    pub w_max: f32,
    theta_m: f32,
    activity_avg: f32,
}

impl BcmRule {
    pub fn new(weight: f32, eta: f32, tau_theta: f32) -> Self {
        Self {
            weight,
            eta,
            tau_theta,
            w_min: 0.0,
            w_max: 1.0,
            theta_m: 0.5,
            activity_avg: 0.0,
        }
    }
}

impl PlasticityRule for BcmRule {
    fn step(&mut self, pre_spike: bool, post_spike: bool, _reward: f32, dt: f32) {
        let x = if pre_spike { 1.0f32 } else { 0.0 };
        let y = if post_spike { 1.0f32 } else { 0.0 };

        // BCM weight update
        self.weight += self.eta * y * (y - self.theta_m) * x * dt;
        self.weight = self.weight.clamp(self.w_min, self.w_max);

        // Update sliding threshold
        self.activity_avg += (y - self.activity_avg) * (dt / self.tau_theta);
        self.theta_m +=
            (self.activity_avg * self.activity_avg - self.theta_m) * (dt / self.tau_theta);
        self.theta_m = self.theta_m.max(0.01); // prevent collapse
    }

    fn reset(&mut self) {
        self.activity_avg = 0.0;
        self.theta_m = 0.5;
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn rule_id(&self) -> u32 {
        3
    }

    fn get_state(&self) -> Vec<f32> {
        vec![self.weight, self.theta_m, self.activity_avg]
    }

    fn legacy_v1_state_len(&self) -> usize {
        2
    }

    fn set_state(&mut self, state: &[f32]) {
        if state.len() >= 2 {
            self.weight = state[0];
            self.theta_m = state[1];
            self.activity_avg = if state.len() >= 3 { state[2] } else { 0.0 };
        }
    }
}

// ---------------------------------------------------------------------------
// FFI-safe wrapper (trait objects are fat pointers, can't pass through C-FFI)
// ---------------------------------------------------------------------------

/// Concrete enum wrapper for FFI dispatch.
pub enum RuleHandle {
    Eligent(EligentRule),
    Stdp(StdpRule),
    RewardStdp(RewardStdpRule),
    Bcm(BcmRule),
}

impl RuleHandle {
    fn as_rule(&mut self) -> &mut dyn PlasticityRule {
        match self {
            RuleHandle::Eligent(r) => r,
            RuleHandle::Stdp(r) => r,
            RuleHandle::RewardStdp(r) => r,
            RuleHandle::Bcm(r) => r,
        }
    }

    fn as_rule_ref(&self) -> &dyn PlasticityRule {
        match self {
            RuleHandle::Eligent(r) => r,
            RuleHandle::Stdp(r) => r,
            RuleHandle::RewardStdp(r) => r,
            RuleHandle::Bcm(r) => r,
        }
    }
}

/// Create a plasticity rule by type ID.
///
/// | rule_type | Rule |
/// |-----------|------|
/// | 0 | ELIGENT |
/// | 1 | STDP |
/// | 2 | R-STDP |
/// | 3 | BCM |
///
/// Caller must free with `destroy_rule`.
#[no_mangle]
pub extern "C" fn create_rule(
    rule_type: u32,
    weight: f32,
    param_a: f32,
    param_b: f32,
) -> *mut Held<RuleHandle> {
    contained(std::ptr::null_mut(), || {
        if rule_type > 3
            || !weight.is_finite()
            || !(0.0..=1.0).contains(&weight)
            || !param_a.is_finite()
            || param_a < 0.0
            || !param_b.is_finite()
            || param_b < 0.0
        {
            return std::ptr::null_mut();
        }
        let handle = match rule_type {
            0 => RuleHandle::Eligent(EligentRule {
                threshold: 1.0,
                target_rate: param_a.max(0.01),
                eta_intrinsic: 0.001,
                eligibility_trace: 0.0,
                tau_e: param_b.max(0.01),
                weight,
                sum_weights: weight,
                target_sum_weights: 1.0,
            }),
            1 => RuleHandle::Stdp(StdpRule::new(
                weight,
                param_a.max(0.001),
                param_a.max(0.001) * 0.5,
                20.0,
                20.0,
            )),
            2 => RuleHandle::RewardStdp(RewardStdpRule::new(
                weight,
                param_a.max(0.001),
                param_a.max(0.001) * 0.5,
                20.0,
                20.0,
                param_b.max(0.01),
            )),
            3 => RuleHandle::Bcm(BcmRule::new(weight, param_a.max(0.0001), param_b.max(1.0))),
            _ => return std::ptr::null_mut(),
        };
        Held::into_raw(handle)
    })
}

/// Backward-compatible FFI entry point for ELIGENT rule.
#[no_mangle]
pub extern "C" fn create_learner(
    threshold: f32,
    target_rate: f32,
    weight: f32,
) -> *mut Held<EligentRule> {
    contained(std::ptr::null_mut(), || {
        if !threshold.is_finite()
            || threshold <= 0.0
            || !target_rate.is_finite()
            || target_rate < 0.0
            || !weight.is_finite()
            || !(0.0..=1.0).contains(&weight)
        {
            return std::ptr::null_mut();
        }
        let state = EligentRule {
            threshold,
            target_rate,
            eta_intrinsic: 0.001,
            eligibility_trace: 0.0,
            tau_e: 0.95,
            weight,
            sum_weights: weight,
            target_sum_weights: 1.0,
        };
        Held::into_raw(state)
    })
}

/// Maximum element count for a `f32` slice constructed across C-FFI without
/// exceeding `isize::MAX` bytes.
const MAX_FFI_F32_ELEMENTS: usize = (isize::MAX as usize) / std::mem::size_of::<f32>();

/// Maximum byte length accepted by byte-slice FFI entrypoints.
const MAX_FFI_BYTES: usize = isize::MAX as usize;

/// Step a rule through one timestep.
///
/// # Safety
/// `ptr` must have been returned by `create_rule`.
#[no_mangle]
pub unsafe extern "C" fn step_rule(
    ptr: *mut Held<RuleHandle>,
    pre_spike: bool,
    post_spike: bool,
    reward: f32,
    dt: f32,
) -> u32 {
    contained(STATUS_PANICKED, || {
        if ptr.is_null() || !ptr.is_aligned() || !reward.is_finite() || !dt.is_finite() || dt <= 0.0
        {
            return STATUS_REFUSED;
        }
        // SAFETY: `ptr` is non-null, aligned to `Held<RuleHandle>`, and live per caller contract.
        let Some(mut handle) = unsafe { &mut *ptr }.change() else {
            return STATUS_PANICKED;
        };
        handle.as_rule().step(pre_spike, post_spike, reward, dt);
        STATUS_DONE
    })
}

/// Get current weight from a rule.
///
/// The answer is no number for a refused pointer and for a rule on which a call panicked.
///
/// # Safety
/// `ptr` must have been returned by `create_rule`.
#[no_mangle]
pub unsafe extern "C" fn get_rule_weight(ptr: *const Held<RuleHandle>) -> f32 {
    contained(f32::NAN, || {
        if ptr.is_null() || !ptr.is_aligned() {
            return f32::NAN;
        }
        // SAFETY: `ptr` is non-null, aligned to `Held<RuleHandle>`, and live per caller contract.
        let Some(handle) = unsafe { &*ptr }.read() else {
            return f32::NAN;
        };
        handle.as_rule_ref().weight()
    })
}

/// Reset a rule's internal state.
///
/// # Safety
/// `ptr` must have been returned by `create_rule`.
#[no_mangle]
pub unsafe extern "C" fn reset_rule(ptr: *mut Held<RuleHandle>) -> u32 {
    contained(STATUS_PANICKED, || {
        if ptr.is_null() || !ptr.is_aligned() {
            return STATUS_REFUSED;
        }
        // SAFETY: `ptr` is non-null, aligned to `Held<RuleHandle>`, and live per caller contract.
        let mut handle = unsafe { &mut *ptr }.reset();
        handle.as_rule().reset();
        STATUS_DONE
    })
}

/// Destroy a rule instance.
///
/// # Safety
/// `ptr` must have been returned by `create_rule`.
#[no_mangle]
pub unsafe extern "C" fn destroy_rule(ptr: *mut Held<RuleHandle>) -> u32 {
    contained(STATUS_PANICKED, || {
        if !ptr.is_null() {
            if !ptr.is_aligned() {
                return STATUS_REFUSED;
            }
            // SAFETY: `ptr` is non-null, aligned, and was allocated by `create_rule`.
            let _ = unsafe { Box::from_raw(ptr) };
        }
        STATUS_DONE
    })
}

#[no_mangle]
pub extern "C" fn create_online_o1_synapse(
    weight_bits: u8,
    trace_bits: u8,
    reward_bits: u8,
    learning_shift: u8,
    trace_decay_shift: u8,
    initial_weight: u32,
) -> *mut Held<OnlineO1Synapse> {
    contained(std::ptr::null_mut(), || {
        let Ok(config) = OnlineO1Config::new(
            weight_bits,
            trace_bits,
            reward_bits,
            learning_shift,
            trace_decay_shift,
        ) else {
            return std::ptr::null_mut();
        };
        let Ok(synapse) = OnlineO1Synapse::new(config, initial_weight) else {
            return std::ptr::null_mut();
        };
        Held::into_raw(synapse)
    })
}

#[no_mangle]
/// Advance one bounded fixed-point synapse.
///
/// The answer is all zero for a refused pointer; [`online_o1_per_synapse_state_bits`] is 0 then too.
///
/// # Safety
/// `ptr` must be live and must have been returned by
/// [`create_online_o1_synapse`].
pub unsafe extern "C" fn step_online_o1_synapse(
    ptr: *mut Held<OnlineO1Synapse>,
    pre_spike: bool,
    post_spike: bool,
    reward: i32,
) -> OnlineO1Snapshot {
    contained(OnlineO1Snapshot::default(), || {
        if ptr.is_null() || !ptr.is_aligned() {
            return OnlineO1Snapshot::default();
        }
        // SAFETY: `ptr` is non-null, aligned to `Held<OnlineO1Synapse>`, and live per caller contract.
        unsafe { &mut *ptr }
            .change()
            .map_or_else(OnlineO1Snapshot::default, |mut synapse| {
                synapse.step(pre_spike, post_spike, reward)
            })
    })
}

#[no_mangle]
/// Return the fixed-point state footprint for one live synapse.
///
/// # Safety
/// `ptr` must be null or a live pointer returned by
/// [`create_online_o1_synapse`].
pub unsafe extern "C" fn online_o1_per_synapse_state_bits(
    ptr: *const Held<OnlineO1Synapse>,
) -> u32 {
    contained(0, || {
        if ptr.is_null() || !ptr.is_aligned() {
            return 0;
        }
        // SAFETY: `ptr` is non-null, aligned to `Held<OnlineO1Synapse>`, and live per caller contract.
        unsafe { &*ptr }
            .read()
            .map_or(0, OnlineO1Synapse::per_synapse_state_bits)
    })
}

#[no_mangle]
/// Release one bounded fixed-point synapse.
///
/// # Safety
/// A non-null `ptr` must have been returned by [`create_online_o1_synapse`]
/// and must not have been released previously.
pub unsafe extern "C" fn destroy_online_o1_synapse(ptr: *mut Held<OnlineO1Synapse>) -> u32 {
    contained(STATUS_PANICKED, || {
        if !ptr.is_null() {
            if !ptr.is_aligned() {
                return STATUS_REFUSED;
            }
            // SAFETY: `ptr` is non-null, aligned, and was allocated by `create_online_o1_synapse`.
            let _ = unsafe { Box::from_raw(ptr) };
        }
        STATUS_DONE
    })
}

/// Backward-compatible FFI for ELIGENT learner step.
///
/// # Safety
/// `ptr` must be null or a live pointer returned by [`create_learner`].
#[no_mangle]
pub unsafe extern "C" fn step_learner(
    ptr: *mut Held<EligentRule>,
    fired: bool,
    pre_spike: bool,
    global_reward: f32,
    dt: f32,
) -> u32 {
    contained(STATUS_PANICKED, || {
        if ptr.is_null()
            || !ptr.is_aligned()
            || !global_reward.is_finite()
            || !dt.is_finite()
            || dt <= 0.0
        {
            return STATUS_REFUSED;
        }
        // SAFETY: `ptr` is non-null, aligned to `Held<EligentRule>`, and live per caller contract.
        let Some(mut state) = unsafe { &mut *ptr }.change() else {
            return STATUS_PANICKED;
        };
        state.step(pre_spike, fired, global_reward, dt);
        STATUS_DONE
    })
}

/// Backward-compatible FFI for ELIGENT learner destruction.
///
/// # Safety
/// A non-null `ptr` must have been returned by [`create_learner`] and must not
/// have been released previously.
#[no_mangle]
pub unsafe extern "C" fn destroy_learner(ptr: *mut Held<EligentRule>) -> u32 {
    contained(STATUS_PANICKED, || {
        if !ptr.is_null() {
            if !ptr.is_aligned() {
                return STATUS_REFUSED;
            }
            // SAFETY: `ptr` is non-null, aligned, and was allocated by `create_learner`.
            unsafe {
                let _ = Box::from_raw(ptr);
            }
        }
        STATUS_DONE
    })
}

// ---------------------------------------------------------------------------
// Batched Vector Execution
// ---------------------------------------------------------------------------

/// Batched FFI execution for vector arrays. A spike is a byte that is 0 or 1.
///
/// # Safety
/// `ptr` must be live, and each input pointer must reference `count` readable
/// values for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn step_rule_batched(
    ptr: *mut Held<RuleHandle>,
    pre_spikes: *const u8,
    post_spikes: *const u8,
    rewards: *const f32,
    count: usize,
    dt: f32,
) -> u32 {
    contained(STATUS_PANICKED, || {
        if count == 0
            || count > MAX_FFI_F32_ELEMENTS
            || ptr.is_null()
            || !ptr.is_aligned()
            || pre_spikes.is_null()
            || post_spikes.is_null()
            || rewards.is_null()
            || !rewards.is_aligned()
            || !dt.is_finite()
            || dt <= 0.0
        {
            return STATUS_REFUSED;
        }
        // SAFETY: `ptr` is non-null, aligned to `Held<RuleHandle>`, and live per caller contract.
        let Some(mut handle) = unsafe { &mut *ptr }.change() else {
            return STATUS_PANICKED;
        };
        // SAFETY: `pre_spikes` is non-null and valid for `count` readable bytes per contract.
        let pre_slice = unsafe { std::slice::from_raw_parts(pre_spikes, count) };
        // SAFETY: `post_spikes` is non-null and valid for `count` readable bytes per contract.
        let post_slice = unsafe { std::slice::from_raw_parts(post_spikes, count) };
        // SAFETY: `rewards` is non-null, aligned to `f32`, and valid for `count <= MAX_FFI_F32_ELEMENTS` elements.
        let rew_slice = unsafe { std::slice::from_raw_parts(rewards, count) };
        if !are_flags(pre_slice)
            || !are_flags(post_slice)
            || rew_slice.iter().any(|reward| !reward.is_finite())
        {
            return STATUS_REFUSED;
        }

        let rule = handle.as_rule();
        for i in 0..count {
            rule.step(pre_slice[i] == 1, post_slice[i] == 1, rew_slice[i], dt);
        }
        STATUS_DONE
    })
}

/// Batched FFI execution for ELIGENT legacy vectors. A spike is a byte that is 0 or 1.
///
/// # Safety
/// `ptr` must be live, and each input pointer must reference `count` readable
/// values for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn step_learner_batched(
    ptr: *mut Held<EligentRule>,
    fired: *const u8,
    pre_spikes: *const u8,
    rewards: *const f32,
    count: usize,
    dt: f32,
) -> u32 {
    contained(STATUS_PANICKED, || {
        if count == 0
            || count > MAX_FFI_F32_ELEMENTS
            || ptr.is_null()
            || !ptr.is_aligned()
            || fired.is_null()
            || pre_spikes.is_null()
            || rewards.is_null()
            || !rewards.is_aligned()
            || !dt.is_finite()
            || dt <= 0.0
        {
            return STATUS_REFUSED;
        }
        // SAFETY: `ptr` is non-null, aligned to `Held<EligentRule>`, and live per caller contract.
        let Some(mut state) = unsafe { &mut *ptr }.change() else {
            return STATUS_PANICKED;
        };
        // SAFETY: `fired` is non-null and valid for `count` readable bytes per contract.
        let fired_slice = unsafe { std::slice::from_raw_parts(fired, count) };
        // SAFETY: `pre_spikes` is non-null and valid for `count` readable bytes per contract.
        let pre_slice = unsafe { std::slice::from_raw_parts(pre_spikes, count) };
        // SAFETY: `rewards` is non-null, aligned to `f32`, and valid for `count <= MAX_FFI_F32_ELEMENTS` elements.
        let rew_slice = unsafe { std::slice::from_raw_parts(rewards, count) };
        if !are_flags(fired_slice)
            || !are_flags(pre_slice)
            || rew_slice.iter().any(|reward| !reward.is_finite())
        {
            return STATUS_REFUSED;
        }

        for i in 0..count {
            state.step(pre_slice[i] == 1, fired_slice[i] == 1, rew_slice[i], dt);
        }
        STATUS_DONE
    })
}

// WGPU backend FFI.

// This helper mirrors the fixed public ABI and shader parameter block.
#[allow(clippy::too_many_arguments)]
fn create_wgpu_layer_impl(
    count: usize,
    rule_type: u32,
    initial_weight: f32,
    a_plus: f32,
    a_minus: f32,
    tau_plus: f32,
    tau_minus: f32,
    param_c: f32,
    param_d: f32,
) -> *mut Held<WgpuRuleLayer> {
    let parameters = [
        initial_weight,
        a_plus,
        a_minus,
        tau_plus,
        tau_minus,
        param_c,
        param_d,
    ];
    if count == 0
        || count > u32::MAX as usize
        || rule_type > 3
        || parameters.iter().any(|value| !value.is_finite())
        || !(0.0..=1.0).contains(&initial_weight)
        || a_plus < 0.0
        || a_minus < 0.0
        || tau_plus <= 0.0
        || tau_minus <= 0.0
        || param_c <= 0.0
        || param_d < 0.0
    {
        return std::ptr::null_mut();
    }
    WgpuRuleLayer::new(
        count,
        rule_type,
        initial_weight,
        a_plus,
        a_minus,
        tau_plus,
        tau_minus,
        param_c,
        param_d,
    )
    .map_or(std::ptr::null_mut(), Held::into_raw)
}

/// Return how many bytes one vector of a WGPU layer may have here, 0 without an adapter.
///
/// A layer of `count` rules needs `4 * count` bytes. The first call that asks for
/// the adapter decides for the process.
#[no_mangle]
pub extern "C" fn wgpu_storage_bytes() -> u64 {
    contained(0, wgpu_backend::storage_bytes)
}

#[no_mangle]
pub extern "C" fn create_wgpu_layer(
    count: usize,
    rule_type: u32,
    a_plus: f32,
    a_minus: f32,
    tau_plus: f32,
    tau_minus: f32,
    param_c: f32,
    param_d: f32,
) -> *mut Held<WgpuRuleLayer> {
    contained(std::ptr::null_mut(), || {
        create_wgpu_layer_impl(
            count, rule_type, 0.5, a_plus, a_minus, tau_plus, tau_minus, param_c, param_d,
        )
    })
}

#[no_mangle]
// This exported signature is a stable C ABI, not an internal Rust API.
#[allow(clippy::too_many_arguments)]
pub extern "C" fn create_wgpu_layer_with_weight(
    count: usize,
    rule_type: u32,
    initial_weight: f32,
    a_plus: f32,
    a_minus: f32,
    tau_plus: f32,
    tau_minus: f32,
    param_c: f32,
    param_d: f32,
) -> *mut Held<WgpuRuleLayer> {
    contained(std::ptr::null_mut(), || {
        create_wgpu_layer_impl(
            count,
            rule_type,
            initial_weight,
            a_plus,
            a_minus,
            tau_plus,
            tau_minus,
            param_c,
            param_d,
        )
    })
}

/// Advance one WGPU rule layer.
///
/// # Safety
/// `mgr` must be live, while `pre_probs` and `post_probs` must each reference
/// `mgr.count` values. A non-null `rewards` pointer has the same requirement.
#[no_mangle]
pub unsafe extern "C" fn step_wgpu_layer(
    mgr: *mut Held<WgpuRuleLayer>,
    pre_probs: *const f32,
    post_probs: *const f32,
    rewards: *const f32,
    dt: f32,
) -> u32 {
    contained(STATUS_PANICKED, || {
        if mgr.is_null()
            || !mgr.is_aligned()
            || pre_probs.is_null()
            || !pre_probs.is_aligned()
            || post_probs.is_null()
            || !post_probs.is_aligned()
            || (!rewards.is_null() && !rewards.is_aligned())
            || !dt.is_finite()
            || dt <= 0.0
        {
            return STATUS_REFUSED;
        }
        // SAFETY: `mgr` is non-null, aligned to `Held<WgpuRuleLayer>`, and live per caller contract.
        let Some(mut layer) = unsafe { &mut *mgr }.change() else {
            return STATUS_PANICKED;
        };
        let count = layer.count as usize;
        if count > MAX_FFI_F32_ELEMENTS {
            return STATUS_REFUSED;
        }
        // SAFETY: `pre_probs` is non-null, aligned to `f32`, and valid for `count` readable values.
        let pre_slice = unsafe { std::slice::from_raw_parts(pre_probs, count) };
        // SAFETY: `post_probs` is non-null, aligned to `f32`, and valid for `count` readable values.
        let post_slice = unsafe { std::slice::from_raw_parts(post_probs, count) };
        let reward_slice = if !rewards.is_null() {
            // SAFETY: `rewards` is non-null, aligned to `f32`, and valid for `count` readable values.
            unsafe { std::slice::from_raw_parts(rewards, count) }
        } else {
            &[]
        };

        if layer.step(pre_slice, post_slice, reward_slice, dt) {
            STATUS_DONE
        } else {
            STATUS_REFUSED
        }
    })
}

/// Copy every WGPU weight into a caller-owned buffer.
///
/// # Safety
/// `mgr` must be live and `out_weights` must reference at least `mgr.count`
/// writable `f32` values.
#[no_mangle]
pub unsafe extern "C" fn get_wgpu_weights(
    mgr: *mut Held<WgpuRuleLayer>,
    out_weights: *mut f32,
) -> u32 {
    contained(STATUS_PANICKED, || {
        if mgr.is_null() || !mgr.is_aligned() || out_weights.is_null() || !out_weights.is_aligned()
        {
            return STATUS_REFUSED;
        }
        // SAFETY: `mgr` is non-null, aligned to `Held<WgpuRuleLayer>`, and live per caller contract.
        let Some(layer) = unsafe { &*mgr }.read() else {
            return STATUS_PANICKED;
        };
        let Some(weights) = layer.get_weights() else {
            return STATUS_UNAVAILABLE;
        };
        let expected = layer.count as usize;
        if weights.len() < expected || expected > MAX_FFI_F32_ELEMENTS {
            return STATUS_UNAVAILABLE;
        }
        // SAFETY: `weights` has at least `expected` elements, `out_weights` is non-null,
        // aligned to `f32`, and writable for `expected` elements per caller contract, and
        // the freshly allocated readback `Vec<f32>` cannot overlap `out_weights`.
        unsafe {
            std::ptr::copy_nonoverlapping(weights.as_ptr(), out_weights, expected);
        }
        STATUS_DONE
    })
}

/// Replace every WGPU weight through a length-aware buffer boundary.
///
/// # Safety
/// `mgr` must be live and `weights` must reference `count` readable values.
#[no_mangle]
pub unsafe extern "C" fn set_wgpu_weights(
    mgr: *mut Held<WgpuRuleLayer>,
    weights: *const f32,
    count: usize,
) -> bool {
    contained(false, || {
        if mgr.is_null()
            || !mgr.is_aligned()
            || weights.is_null()
            || !weights.is_aligned()
            || count > MAX_FFI_F32_ELEMENTS
        {
            return false;
        }
        // SAFETY: `mgr` is non-null, aligned to `Held<WgpuRuleLayer>`, and live per caller contract.
        let Some(mut layer) = unsafe { &mut *mgr }.change() else {
            return false;
        };
        if count != layer.count as usize {
            return false;
        }
        // SAFETY: `weights` is non-null, aligned to `f32`, and valid for `count` readable values.
        let input = unsafe { std::slice::from_raw_parts(weights, count) };
        layer.set_weights(input)
    })
}

/// Select deterministic WGPU event sampling for one layer.
///
/// # Safety
/// `mgr` must be null or a live pointer returned by a WGPU layer constructor.
#[no_mangle]
pub unsafe extern "C" fn set_wgpu_layer_seed(mgr: *mut Held<WgpuRuleLayer>, seed: u32) -> u32 {
    contained(STATUS_PANICKED, || {
        if mgr.is_null() || !mgr.is_aligned() {
            return STATUS_REFUSED;
        }
        // SAFETY: `mgr` is non-null, aligned to `Held<WgpuRuleLayer>`, and live per caller contract.
        let Some(mut layer) = unsafe { &mut *mgr }.change() else {
            return STATUS_PANICKED;
        };
        layer.set_deterministic_mode(seed);
        STATUS_DONE
    })
}

/// Reset a WGPU rule layer's traces. See `WgpuRuleLayer::reset`.
///
/// # Safety
/// `mgr` must have been returned by `create_wgpu_layer`.
#[no_mangle]
pub unsafe extern "C" fn reset_wgpu_layer(mgr: *mut Held<WgpuRuleLayer>) -> u32 {
    contained(STATUS_PANICKED, || {
        if mgr.is_null() || !mgr.is_aligned() {
            return STATUS_REFUSED;
        }
        // SAFETY: `mgr` is non-null, aligned to `Held<WgpuRuleLayer>`, and live per caller contract.
        let mut layer = unsafe { &mut *mgr }.reset();
        layer.reset();
        STATUS_DONE
    })
}

/// Release one WGPU layer.
///
/// # Safety
/// A non-null `mgr` must have been returned by a WGPU layer constructor and
/// must not have been released previously.
#[no_mangle]
pub unsafe extern "C" fn free_wgpu_layer(mgr: *mut Held<WgpuRuleLayer>) -> u32 {
    contained(STATUS_PANICKED, || {
        if !mgr.is_null() {
            if !mgr.is_aligned() {
                return STATUS_REFUSED;
            }
            // SAFETY: `mgr` is non-null, aligned, and was allocated by `create_wgpu_layer_impl`.
            unsafe {
                drop(Box::from_raw(mgr));
            }
        }
        STATUS_DONE
    })
}

// ---------------------------------------------------------------------------
// Spatial Layer Parallelization (Rayon)
// ---------------------------------------------------------------------------

pub struct RuleLayerHandle {
    pub rules: Vec<Box<dyn PlasticityRule>>,
}

/// Create a validated Rayon rule layer and return its owned handle.
#[no_mangle]
pub extern "C" fn create_rule_layer(
    count: usize,
    rule_type: u32,
    weight: f32,
    param_a: f32,
    param_b: f32,
) -> *mut Held<RuleLayerHandle> {
    contained(std::ptr::null_mut(), || {
        if count == 0
            || rule_type > 3
            || !weight.is_finite()
            || !(0.0..=1.0).contains(&weight)
            || !param_a.is_finite()
            || param_a < 0.0
            || !param_b.is_finite()
            || param_b < 0.0
        {
            return std::ptr::null_mut();
        }
        if count > MAX_FFI_F32_ELEMENTS {
            return std::ptr::null_mut();
        }
        let mut rules = Vec::new();
        if rules.try_reserve_exact(count).is_err() {
            return std::ptr::null_mut();
        }
        for _ in 0..count {
            let rule: Box<dyn PlasticityRule> = match rule_type {
                0 => Box::new(EligentRule {
                    threshold: 1.0,
                    target_rate: param_a.max(0.01),
                    eta_intrinsic: 0.001,
                    eligibility_trace: 0.0,
                    tau_e: param_b.max(0.01),
                    weight,
                    sum_weights: weight,
                    target_sum_weights: 1.0,
                }),
                1 => Box::new(StdpRule::new(
                    weight,
                    param_a.max(0.001),
                    param_a.max(0.001) * 0.5,
                    20.0,
                    20.0,
                )),
                2 => Box::new(RewardStdpRule::new(
                    weight,
                    param_a.max(0.001),
                    param_a.max(0.001) * 0.5,
                    20.0,
                    20.0,
                    param_b.max(0.01),
                )),
                3 => Box::new(BcmRule::new(weight, param_a.max(0.0001), param_b.max(1.0))),
                _ => Box::new(StdpRule::new(
                    weight,
                    param_a.max(0.001),
                    param_a.max(0.001) * 0.5,
                    20.0,
                    20.0,
                )),
            };
            rules.push(rule);
        }

        Held::into_raw(RuleLayerHandle { rules })
    })
}

/// Advance every rule from equal-length spike and reward arrays. A spike is a byte that is 0 or 1.
///
/// # Safety
/// `layer_ptr` must be live, and all input pointers must reference at least the
/// layer's rule count in readable values.
#[no_mangle]
pub unsafe extern "C" fn step_rule_layer(
    layer_ptr: *mut Held<RuleLayerHandle>,
    pre_spikes: *const u8,
    post_spikes: *const u8,
    rewards: *const f32,
    dt: f32,
) -> u32 {
    contained(STATUS_PANICKED, || {
        if layer_ptr.is_null()
            || !layer_ptr.is_aligned()
            || pre_spikes.is_null()
            || post_spikes.is_null()
            || rewards.is_null()
            || !rewards.is_aligned()
            || !dt.is_finite()
            || dt <= 0.0
        {
            return STATUS_REFUSED;
        }
        // SAFETY: `layer_ptr` is non-null, aligned to `Held<RuleLayerHandle>`, and live per contract.
        let Some(mut layer) = unsafe { &mut *layer_ptr }.change() else {
            return STATUS_PANICKED;
        };
        let count = layer.rules.len();
        if count > MAX_FFI_F32_ELEMENTS {
            return STATUS_REFUSED;
        }

        // SAFETY: `pre_spikes` is non-null and valid for `count` readable bytes per contract.
        let pre_slice = unsafe { std::slice::from_raw_parts(pre_spikes, count) };
        // SAFETY: `post_spikes` is non-null and valid for `count` readable bytes per contract.
        let post_slice = unsafe { std::slice::from_raw_parts(post_spikes, count) };
        // SAFETY: `rewards` is non-null, aligned to `f32`, and valid for `count` readable values.
        let rew_slice = unsafe { std::slice::from_raw_parts(rewards, count) };
        if !are_flags(pre_slice)
            || !are_flags(post_slice)
            || rew_slice.iter().any(|reward| !reward.is_finite())
        {
            return STATUS_REFUSED;
        }

        layer
            .rules
            .par_iter_mut()
            .zip(pre_slice.par_iter())
            .zip(post_slice.par_iter())
            .zip(rew_slice.par_iter())
            .for_each(|(((rule, &pre), &post), &rew)| {
                rule.step(pre == 1, post == 1, rew, dt);
            });
        STATUS_DONE
    })
}

/// Sample analog probabilities and advance every rule deterministically.
///
/// # Safety
/// `layer_ptr` must be live, and all input pointers must reference at least the
/// layer's rule count in readable values.
#[no_mangle]
pub unsafe extern "C" fn step_rule_layer_analog(
    layer_ptr: *mut Held<RuleLayerHandle>,
    pre_probs: *const f32,
    post_probs: *const f32,
    rewards: *const f32,
    seed: u64,
    dt: f32,
) -> u32 {
    contained(STATUS_PANICKED, || {
        if layer_ptr.is_null()
            || !layer_ptr.is_aligned()
            || pre_probs.is_null()
            || !pre_probs.is_aligned()
            || post_probs.is_null()
            || !post_probs.is_aligned()
            || rewards.is_null()
            || !rewards.is_aligned()
            || !dt.is_finite()
            || dt <= 0.0
        {
            return STATUS_REFUSED;
        }
        // SAFETY: `layer_ptr` is non-null, aligned to `Held<RuleLayerHandle>`, and live per contract.
        let Some(mut layer) = unsafe { &mut *layer_ptr }.change() else {
            return STATUS_PANICKED;
        };
        let count = layer.rules.len();
        if count > MAX_FFI_F32_ELEMENTS {
            return STATUS_REFUSED;
        }

        // SAFETY: `pre_probs` is non-null, aligned to `f32`, and valid for `count` readable values.
        let pre_slice = unsafe { std::slice::from_raw_parts(pre_probs, count) };
        // SAFETY: `post_probs` is non-null, aligned to `f32`, and valid for `count` readable values.
        let post_slice = unsafe { std::slice::from_raw_parts(post_probs, count) };
        // SAFETY: `rewards` is non-null, aligned to `f32`, and valid for `count` readable values.
        let rew_slice = unsafe { std::slice::from_raw_parts(rewards, count) };
        let invalid_probability = |value: &f32| !value.is_finite() || !(0.0..=1.0).contains(value);
        if pre_slice.iter().any(invalid_probability)
            || post_slice.iter().any(invalid_probability)
            || rew_slice.iter().any(|reward| !reward.is_finite())
        {
            return STATUS_REFUSED;
        }

        use rand::{RngExt, SeedableRng};
        use rand_xoshiro::Xoshiro256PlusPlus;

        layer
            .rules
            .par_iter_mut()
            .zip(pre_slice.par_iter())
            .zip(post_slice.par_iter())
            .zip(rew_slice.par_iter())
            .enumerate()
            .for_each(|(idx, (((rule, &pre_p), &post_p), &rew))| {
                // Domain-separate the batch seed, spatial index and pre/post tag.
                // Mixing each dimension before combination removes seed+index
                // diagonal copies. Fixed-dimension maps are bijections; arbitrary
                // tuples can still collide in a finite 64-bit seed space.
                // Bias the spatial domain independently of the Python counter mixer.
                let spatial = mix_u64((idx as u64).wrapping_add(0x9e37_79b9_7f4a_7c15));
                let mut pre_rng = Xoshiro256PlusPlus::seed_from_u64(mix_u64(
                    seed ^ spatial ^ 0x243f_6a88_85a3_08d3,
                ));
                let mut post_rng = Xoshiro256PlusPlus::seed_from_u64(mix_u64(
                    seed ^ spatial ^ 0x1319_8a2e_0370_7344,
                ));
                let pre_spike = pre_rng.random::<f32>() < pre_p;
                let post_spike = post_rng.random::<f32>() < post_p;
                rule.step(pre_spike, post_spike, rew, dt);
            });
        STATUS_DONE
    })
}

/// SplitMix64 finalizer: a permutation, not a cryptographic generator.
fn mix_u64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Copy every Rayon-layer weight into a caller-owned buffer.
///
/// # Safety
/// `layer_ptr` must be live and `out_weights` must reference at least the
/// layer's rule count in writable `f32` values.
#[no_mangle]
pub unsafe extern "C" fn get_rule_layer_weights(
    layer_ptr: *const Held<RuleLayerHandle>,
    out_weights: *mut f32,
) -> u32 {
    contained(STATUS_PANICKED, || {
        if layer_ptr.is_null()
            || !layer_ptr.is_aligned()
            || out_weights.is_null()
            || !out_weights.is_aligned()
        {
            return STATUS_REFUSED;
        }
        // SAFETY: `layer_ptr` is non-null, aligned to `Held<RuleLayerHandle>`, and live per contract.
        let Some(layer) = unsafe { &*layer_ptr }.read() else {
            return STATUS_PANICKED;
        };
        let count = layer.rules.len();
        if count > MAX_FFI_F32_ELEMENTS {
            return STATUS_REFUSED;
        }
        // SAFETY: `out_weights` is non-null, aligned to `f32`, and writable for `count` values.
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_weights, count) };

        layer
            .rules
            .par_iter()
            .zip(out_slice.par_iter_mut())
            .for_each(|(rule, out)| {
                *out = rule.weight();
            });
        STATUS_DONE
    })
}

/// Save the versioned layer state to a UTF-8 filesystem path.
///
/// # Safety
/// `layer_ptr` must be live and `filepath` must reference a terminated C string
/// for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn save_rule_layer_batched(
    layer_ptr: *const Held<RuleLayerHandle>,
    filepath: *const std::os::raw::c_char,
) -> bool {
    contained(false, || {
        if layer_ptr.is_null() || !layer_ptr.is_aligned() || filepath.is_null() {
            return false;
        }
        // SAFETY: `filepath` is non-null and references a NUL-terminated C string per contract.
        let c_str = unsafe { std::ffi::CStr::from_ptr(filepath) };
        let path = match c_str.to_str() {
            Ok(s) => s,
            Err(_) => return false,
        };

        // SAFETY: `layer_ptr` is non-null, aligned, and live per caller contract.
        let size = unsafe { get_rule_layer_state_size(layer_ptr) };
        if size == 0 {
            return false;
        }
        let mut buffer = vec![0u8; size];
        // SAFETY: `layer_ptr` is live and `buffer` has `size` writable bytes.
        if !unsafe { get_rule_layer_state_mem(layer_ptr, buffer.as_mut_ptr()) } {
            return false;
        }

        if let Ok(mut file) = std::fs::File::create(path) {
            use std::io::Write;
            file.write_all(&buffer).is_ok()
        } else {
            false
        }
    })
}

/// Load and atomically restore the versioned state from a filesystem path.
///
/// # Safety
/// `layer_ptr` must be live and `filepath` must reference a terminated C string
/// for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn load_rule_layer_batched(
    layer_ptr: *mut Held<RuleLayerHandle>,
    filepath: *const std::os::raw::c_char,
) -> bool {
    contained(false, || {
        if layer_ptr.is_null() || !layer_ptr.is_aligned() || filepath.is_null() {
            return false;
        }
        // SAFETY: `filepath` is non-null and references a NUL-terminated C string per contract.
        let c_str = unsafe { std::ffi::CStr::from_ptr(filepath) };
        let path = match c_str.to_str() {
            Ok(s) => s,
            Err(_) => return false,
        };

        // SAFETY: `layer_ptr` is non-null, aligned, and live per caller contract.
        let max_size = unsafe { get_rule_layer_state_size(layer_ptr) };
        if max_size == 0 {
            return false;
        }

        if let Ok(file) = std::fs::File::open(path) {
            let mut byte_buffer = Vec::new();
            use std::io::Read;
            // Current v2 encoding is strictly >= legacy v1 length for the same layer;
            // reading at most `max_size + 1` bytes prevents unbounded allocation on corrupt files.
            let mut bounded = file.take((max_size as u64).saturating_add(1));
            if bounded.read_to_end(&mut byte_buffer).is_err() || byte_buffer.len() > max_size {
                return false;
            }

            // SAFETY: `layer_ptr` is live and `byte_buffer` owns `byte_buffer.len()` readable bytes.
            unsafe {
                set_rule_layer_state_mem_checked(layer_ptr, byte_buffer.as_ptr(), byte_buffer.len())
            }
        } else {
            false
        }
    })
}

/// Release one Rayon rule layer.
///
/// # Safety
/// A non-null `layer_ptr` must have been returned by [`create_rule_layer`] and
/// must not have been released previously.
#[no_mangle]
pub unsafe extern "C" fn destroy_rule_layer(layer_ptr: *mut Held<RuleLayerHandle>) -> u32 {
    contained(STATUS_PANICKED, || {
        if !layer_ptr.is_null() {
            if !layer_ptr.is_aligned() {
                return STATUS_REFUSED;
            }
            // SAFETY: `layer_ptr` is non-null, aligned, and was allocated by `create_rule_layer`.
            let _ = unsafe { Box::from_raw(layer_ptr) };
        }
        STATUS_DONE
    })
}

/// Reset every rule in a layer to its no-history state.
///
/// Clears traces/accumulators (pre/post trace, eligibility, running activity
/// averages, adaptive thresholds) as defined by each rule's `PlasticityRule::reset`.
/// Learned weights are preserved — the layer keeps its identity.
///
/// # Safety
/// `layer_ptr` must have been returned by `create_rule_layer`.
#[no_mangle]
pub unsafe extern "C" fn reset_rule_layer(layer_ptr: *mut Held<RuleLayerHandle>) -> u32 {
    contained(STATUS_PANICKED, || {
        if layer_ptr.is_null() || !layer_ptr.is_aligned() {
            return STATUS_REFUSED;
        }
        // SAFETY: `layer_ptr` is non-null, aligned to `Held<RuleLayerHandle>`, and live per contract.
        let mut layer = unsafe { &mut *layer_ptr }.reset();
        layer.rules.par_iter_mut().for_each(|rule| rule.reset());
        STATUS_DONE
    })
}

/// Return the encoded byte length required for one layer state.
///
/// # Safety
/// `layer_ptr` must be null or a live pointer returned by
/// [`create_rule_layer`].
#[no_mangle]
pub unsafe extern "C" fn get_rule_layer_state_size(
    layer_ptr: *const Held<RuleLayerHandle>,
) -> usize {
    contained(0, || {
        if layer_ptr.is_null() || !layer_ptr.is_aligned() {
            return 0;
        }
        // SAFETY: `layer_ptr` is non-null, aligned to `Held<RuleLayerHandle>`, and live per contract.
        let Some(layer) = unsafe { &*layer_ptr }.read() else {
            return 0;
        };
        encode_rule_layer(layer).map_or(0, |buffer| buffer.len())
    })
}

/// Copy the encoded state into a caller-owned buffer.
///
/// # Safety
/// `layer_ptr` must be a live rule layer and `out_buffer` must reference at
/// least `get_rule_layer_state_size(layer_ptr)` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn get_rule_layer_state_mem(
    layer_ptr: *const Held<RuleLayerHandle>,
    out_buffer: *mut u8,
) -> bool {
    contained(false, || {
        if layer_ptr.is_null() || !layer_ptr.is_aligned() || out_buffer.is_null() {
            return false;
        }
        // SAFETY: `layer_ptr` is non-null, aligned to `Held<RuleLayerHandle>`, and live per contract.
        let Some(layer) = unsafe { &*layer_ptr }.read() else {
            return false;
        };
        let Some(encoded) = encode_rule_layer(layer) else {
            return false;
        };
        // SAFETY: `out_buffer` is non-null and writable for `encoded.len()` bytes per contract,
        // and the newly allocated `encoded` buffer cannot overlap `out_buffer`.
        unsafe { std::ptr::copy_nonoverlapping(encoded.as_ptr(), out_buffer, encoded.len()) };
        true
    })
}

/// Restore state using the legacy pointer-only ABI.
///
/// # Safety
/// `layer_ptr` must be live and `in_buffer` must reference at least the exact
/// encoded size implied by the current layer. New callers must use
/// [`set_rule_layer_state_mem_checked`] so the allocation length is explicit.
#[no_mangle]
pub unsafe extern "C" fn set_rule_layer_state_mem(
    layer_ptr: *mut Held<RuleLayerHandle>,
    in_buffer: *const u8,
) -> bool {
    contained(false, || {
        if layer_ptr.is_null() || !layer_ptr.is_aligned() || in_buffer.is_null() {
            return false;
        }
        // SAFETY: `layer_ptr` is non-null, aligned, and live per caller contract.
        let expected_len = unsafe { get_rule_layer_state_size(layer_ptr) };
        if expected_len == 0 {
            return false;
        }
        // SAFETY: Caller contract guarantees `in_buffer` holds `expected_len` readable bytes.
        unsafe { set_rule_layer_state_mem_checked(layer_ptr, in_buffer, expected_len) }
    })
}

/// Restore a rule layer from an allocation whose byte length is explicit.
///
/// The complete payload is parsed before any rule is mutated, making malformed
/// input fail atomically.
///
/// # Safety
/// `layer_ptr` must be a live rule layer and `in_buffer` must reference
/// `in_buffer_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn set_rule_layer_state_mem_checked(
    layer_ptr: *mut Held<RuleLayerHandle>,
    in_buffer: *const u8,
    in_buffer_len: usize,
) -> bool {
    contained(false, || {
        if layer_ptr.is_null()
            || !layer_ptr.is_aligned()
            || in_buffer.is_null()
            || in_buffer_len == 0
            || in_buffer_len > MAX_FFI_BYTES
        {
            return false;
        }
        // SAFETY: `layer_ptr` is non-null, aligned to `Held<RuleLayerHandle>`, and live per contract.
        let Some(mut layer) = unsafe { &mut *layer_ptr }.change() else {
            return false;
        };
        let expected: Vec<state_codec::ExpectedRuleLayout> = layer
            .rules
            .iter()
            .map(|rule| state_codec::ExpectedRuleLayout {
                rule_id: rule.rule_id(),
                current_len: rule.get_state().len(),
                legacy_v1_len: rule.legacy_v1_state_len(),
            })
            .collect();
        // SAFETY: `in_buffer` is non-null and valid for `in_buffer_len <= isize::MAX` bytes per contract.
        let input = unsafe { std::slice::from_raw_parts(in_buffer, in_buffer_len) };
        let Some(records) = state_codec::decode(input, &expected) else {
            return false;
        };
        for (rule, record) in layer.rules.iter_mut().zip(records) {
            rule.set_state(&record.values);
        }
        true
    })
}

fn encode_rule_layer(layer: &RuleLayerHandle) -> Option<Vec<u8>> {
    let records: Vec<RuleState> = layer
        .rules
        .iter()
        .map(|rule| RuleState {
            rule_id: rule.rule_id(),
            values: rule.get_state(),
        })
        .collect();
    state_codec::encode(&records)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {

    #[test]
    fn counter_and_spatial_domains_do_not_cancel_on_the_diagonal() {
        let half = vec![0.5; 64];
        let zero = vec![0.0; 64];
        let mut diagonal = std::collections::HashSet::new();
        for index in 0..64 {
            // SAFETY: Test passes valid handles/buffers allocated in this test.
            unsafe {
                let layer = create_rule_layer(64, 1, 0.5, 0.01, 0.012);
                // These are batch seeds produced by the wrapper's counter
                // finalizer with base^counter == index. Exercise native FFI,
                // not merely equality of seed-helper results.
                step_rule_layer_analog(
                    layer,
                    half.as_ptr(),
                    half.as_ptr(),
                    zero.as_ptr(),
                    mix_u64(index as u64),
                    1.0,
                );
                let state = (&(*layer).object.rules)[index].get_state();
                diagonal.insert((state[1] > 0.0, state[2] > 0.0));
                destroy_rule_layer(layer);
            }
        }
        assert!(
            diagonal.len() > 1,
            "counter and spatial coordinates cancel into a constant sample pair"
        );
    }

    #[test]
    fn analog_sampling_does_not_shift_diagonally_between_seeds() {
        // Exercise the exported CPU stepping surface, then inspect real rule traces.
        let count = 512;
        let probabilities = vec![0.5; count];
        let rewards = vec![0.0; count];
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        unsafe {
            let left = create_rule_layer(count, 1, 0.5, 0.01, 0.012);
            let right = create_rule_layer(count, 1, 0.5, 0.01, 0.012);
            assert!(!left.is_null() && !right.is_null());
            step_rule_layer_analog(
                left,
                probabilities.as_ptr(),
                probabilities.as_ptr(),
                rewards.as_ptr(),
                42,
                1.0,
            );
            step_rule_layer_analog(
                right,
                probabilities.as_ptr(),
                probabilities.as_ptr(),
                rewards.as_ptr(),
                43,
                1.0,
            );
            let shifted_matches = (*left)
                .object
                .rules
                .iter()
                .skip(1)
                .zip((*right).object.rules.iter())
                .filter(|(a, b)| a.get_state()[1..] == b.get_state()[1..])
                .count();
            destroy_rule_layer(left);
            destroy_rule_layer(right);
            assert!(
                shifted_matches < 300,
                "adjacent seeds must not copy neighboring synapse streams: {shifted_matches}"
            );
        }
    }
    use super::*;

    #[test]
    fn eligent_weight_changes_with_reward() {
        let mut rule = EligentRule {
            threshold: 1.0,
            target_rate: 0.1,
            eta_intrinsic: 0.001,
            eligibility_trace: 0.0,
            tau_e: 0.95,
            weight: 0.5,
            sum_weights: 0.5,
            target_sum_weights: 1.0,
        };

        let initial = rule.weight();
        // Pre-spike builds eligibility, then reward drives weight change
        rule.step(true, false, 0.0, 1.0);
        rule.step(false, true, 1.0, 1.0);
        assert_ne!(rule.weight(), initial, "Weight should change after reward");
    }

    #[test]
    fn stdp_ltp_direction() {
        let mut rule = StdpRule::new(0.5, 0.1, 0.05, 20.0, 20.0);
        let initial = rule.weight();
        // Pre spike first, then post spike → LTP (potentiation)
        rule.step(true, false, 0.0, 1.0);
        rule.step(false, true, 0.0, 1.0);
        assert!(
            rule.weight() > initial,
            "Pre-before-post should increase weight: {} vs {}",
            rule.weight(),
            initial
        );
    }

    #[test]
    fn stdp_ltd_direction() {
        let mut rule = StdpRule::new(0.5, 0.1, 0.05, 20.0, 20.0);
        let initial = rule.weight();
        // Post spike first, then pre spike → LTD (depression)
        rule.step(false, true, 0.0, 1.0);
        rule.step(true, false, 0.0, 1.0);
        assert!(
            rule.weight() < initial,
            "Post-before-pre should decrease weight: {} vs {}",
            rule.weight(),
            initial
        );
    }

    #[test]
    fn stdp_weight_bounds() {
        let mut rule = StdpRule::new(0.5, 0.1, 0.05, 20.0, 20.0);
        for _ in 0..1000 {
            rule.step(true, true, 0.0, 1.0);
        }
        assert!(rule.weight() >= 0.0 && rule.weight() <= 1.0);
    }

    #[test]
    fn rstdp_no_reward_no_change() {
        let mut rule = RewardStdpRule::new(0.5, 0.1, 0.05, 20.0, 20.0, 0.95);
        let initial = rule.weight();
        // Spikes but no reward → eligibility builds but weight doesn't change
        rule.step(true, false, 0.0, 1.0);
        rule.step(false, true, 0.0, 1.0);
        // Without reward, weight should remain close to initial
        assert!(
            (rule.weight() - initial).abs() < 1e-6,
            "Without reward, weight should not change: {} vs {}",
            rule.weight(),
            initial
        );
    }

    #[test]
    fn rstdp_reward_drives_change() {
        let mut rule = RewardStdpRule::new(0.5, 0.1, 0.05, 20.0, 20.0, 0.95);
        let initial = rule.weight();
        rule.step(true, false, 0.0, 1.0);
        rule.step(false, true, 1.0, 1.0); // reward delivered with post spike
        assert_ne!(rule.weight(), initial, "Reward should drive weight change");
    }

    #[test]
    fn bcm_below_threshold_depresses() {
        let mut rule = BcmRule::new(0.5, 0.1, 10.0);
        rule.theta_m = 1.0; // set high threshold
        let initial = rule.weight();
        // y=1 < θ_m=1.0 → (y - θ_m) = 0, no change on exact boundary
        // But activity below threshold across time should depress
        for _ in 0..10 {
            rule.step(true, false, 0.0, 1.0); // pre but no post → no change
        }
        // Without post spikes, no BCM update (requires y > 0)
        assert_eq!(rule.weight(), initial);
    }

    #[test]
    fn bcm_sliding_threshold() {
        let mut rule = BcmRule::new(0.5, 0.01, 10.0);
        let initial_theta = rule.theta_m;
        // Sustained high activity should raise the sliding threshold
        for _ in 0..100 {
            rule.step(true, true, 0.0, 1.0);
        }
        assert!(
            rule.theta_m > initial_theta,
            "Sustained activity should raise θ_m: {} vs {}",
            rule.theta_m,
            initial_theta
        );
    }

    #[test]
    fn ffi_create_all_rules() {
        for rule_type in 0..4 {
            let ptr = create_rule(rule_type, 0.5, 0.1, 0.95);
            assert!(
                !ptr.is_null(),
                "Rule type {rule_type} should create successfully"
            );
            // SAFETY: Test passes valid handles/buffers allocated in this test.
            unsafe {
                step_rule(ptr, true, false, 0.0, 1.0);
                step_rule(ptr, false, true, 1.0, 1.0);
                let w = get_rule_weight(ptr);
                assert!(
                    w.is_finite(),
                    "Weight should be finite for rule {rule_type}"
                );
                reset_rule(ptr);
                destroy_rule(ptr);
            }
        }
    }

    #[test]
    fn ffi_invalid_rule_type() {
        let ptr = create_rule(99, 0.5, 0.1, 0.95);
        assert!(ptr.is_null());
    }

    #[test]
    fn backward_compat_eligent_ffi() {
        let ptr = create_learner(1.0, 0.1, 0.5);
        assert!(!ptr.is_null());
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        unsafe {
            step_learner(ptr, true, true, 1.0, 1.0);
            destroy_learner(ptr);
        }
    }

    #[test]
    fn ffi_constructors_reject_invalid_numeric_domains() {
        assert!(create_rule(1, f32::NAN, 0.1, 0.2).is_null());
        assert!(create_rule(1, 1.1, 0.1, 0.2).is_null());
        assert!(create_rule(1, 0.5, -0.1, 0.2).is_null());
        assert!(create_learner(0.0, 0.1, 0.5).is_null());
        assert!(create_learner(1.0, -0.1, 0.5).is_null());
        let layer = create_rule_layer(0, 1, 0.5, 0.1, 0.2);
        assert!(layer.is_null());
    }

    #[test]
    fn ffi_rule_rejects_non_finite_events() {
        let ptr = create_rule(1, 0.5, 0.1, 0.2);
        assert!(!ptr.is_null());
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        let before = unsafe { get_rule_weight(ptr) };
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        unsafe {
            step_rule(ptr, true, true, f32::NAN, 1.0);
            step_rule(ptr, true, true, 1.0, 0.0);
        }
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        assert_eq!(unsafe { get_rule_weight(ptr) }, before);
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        unsafe { destroy_rule(ptr) };
    }

    #[test]
    fn checked_rule_layer_state_is_length_aware() {
        let layer = create_rule_layer(2, 1, 0.5, 0.1, 0.2);
        assert!(!layer.is_null());
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        let size = unsafe { get_rule_layer_state_size(layer) };
        let mut encoded = vec![0_u8; size];
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        assert!(unsafe { get_rule_layer_state_mem(layer, encoded.as_mut_ptr()) });
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        assert!(unsafe {
            set_rule_layer_state_mem_checked(layer, encoded.as_ptr(), encoded.len())
        });
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        assert!(!unsafe {
            set_rule_layer_state_mem_checked(layer, encoded.as_ptr(), encoded.len() - 1)
        });
        encoded.push(0);
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        assert!(!unsafe {
            set_rule_layer_state_mem_checked(layer, encoded.as_ptr(), encoded.len())
        });
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        unsafe { destroy_rule_layer(layer) };
    }

    #[test]
    fn rule_reset_clears_traces() {
        let mut rule = StdpRule::new(0.5, 0.1, 0.05, 20.0, 20.0);
        rule.step(true, false, 0.0, 1.0);
        assert!(rule.pre_trace > 0.0);
        rule.reset();
        assert_eq!(rule.pre_trace, 0.0);
        assert_eq!(rule.post_trace, 0.0);
    }

    #[test]
    fn a_trace_of_either_sign_reaches_zero() {
        for start in [i32::MIN + 1, -4096, -9, -1, 0, 1, 9, 4095, i32::MAX] {
            let mut value = start;
            for _ in 0..400 {
                let next = decay_signed(value, 4);
                assert!(next.unsigned_abs() < value.unsigned_abs() || value == 0);
                assert!(next.signum() == value.signum() || next == 0);
                value = next;
            }
            assert_eq!(value, 0);
            assert_eq!(decay_signed(start, 0), start);
        }
        assert_eq!(decay_unsigned(4095, 4, 4095), 3840);
        assert_eq!(decay_unsigned(5000, 0, 4095), 4095);
    }

    #[test]
    fn online_o1_matches_python_reference_trace() {
        let config = OnlineO1Config::new(8, 6, 4, 3, 2).expect("valid online O(1) config");
        let mut synapse = OnlineO1Synapse::new(config, 0).expect("valid online O(1) synapse");
        let events = [
            (true, false, 0),
            (false, true, 7),
            (false, false, 7),
            (false, false, 7),
            (false, false, -7),
            (true, false, 0),
            (false, true, -7),
        ];
        let expected = [
            OnlineO1Snapshot {
                weight: 0,
                pre_trace: 63,
                post_trace: 0,
                eligibility: 0,
            },
            OnlineO1Snapshot {
                weight: 27,
                pre_trace: 48,
                post_trace: 63,
                eligibility: 31,
            },
            OnlineO1Snapshot {
                weight: 48,
                pre_trace: 36,
                post_trace: 48,
                eligibility: 24,
            },
            OnlineO1Snapshot {
                weight: 63,
                pre_trace: 27,
                post_trace: 36,
                eligibility: 18,
            },
            OnlineO1Snapshot {
                weight: 50,
                pre_trace: 21,
                post_trace: 27,
                eligibility: 14,
            },
            OnlineO1Snapshot {
                weight: 50,
                pre_trace: 63,
                post_trace: 21,
                eligibility: -16,
            },
            OnlineO1Snapshot {
                weight: 22,
                pre_trace: 48,
                post_trace: 63,
                eligibility: 31,
            },
        ];

        for ((pre, post, reward), expected_snapshot) in events.into_iter().zip(expected) {
            let observed = synapse.step(pre, post, reward);
            assert_eq!(observed, expected_snapshot);
        }
        assert_eq!(synapse.per_synapse_state_bits(), 26);
    }

    #[test]
    fn eligent_zero_reward_preserves_weight() {
        let mut rule = EligentRule {
            threshold: 1.0,
            target_rate: 0.1,
            eta_intrinsic: 0.001,
            eligibility_trace: 0.0,
            tau_e: 0.95,
            weight: 0.5,
            sum_weights: 0.5,
            target_sum_weights: 1.0,
        };
        rule.step(false, false, 0.0, 1.0);
        assert!(
            (rule.weight() - 0.5).abs() < 1e-6,
            "Zero spikes and zero reward must preserve weight, got {}",
            rule.weight()
        );
        rule.step(true, false, 0.0, 1.0);
        assert!(
            (rule.weight() - 0.5).abs() < 1e-6,
            "Presynaptic spike with zero reward must preserve weight, got {}",
            rule.weight()
        );
    }

    #[test]
    fn eligent_reward_sign_magnitude_and_ceiling_recovery() {
        let make = || EligentRule {
            threshold: 1.0,
            target_rate: 0.1,
            eta_intrinsic: 0.001,
            eligibility_trace: 0.0,
            tau_e: 1.0,
            weight: 0.5,
            sum_weights: 0.5,
            target_sum_weights: 1.0,
        };
        let mut high = make();
        let mut low = make();
        let mut neg = make();

        high.step(true, false, 0.5, 1.0);
        low.step(true, false, 0.1, 1.0);
        neg.step(true, false, -0.5, 1.0);

        assert!(high.weight() > low.weight());
        assert!(low.weight() > 0.5);
        assert!(neg.weight() < 0.5);

        // Saturate at ceiling 1.0, then verify negative reward depresses below 1.0.
        high.step(true, false, 3.0, 1.0);
        assert!((high.weight() - 1.0).abs() < 1e-6);
        assert!((high.sum_weights - 1.0).abs() < 1e-6);
        high.step(true, false, -0.5, 1.0);
        assert!(
            high.weight() < 0.95,
            "Weight must not remain locked at 1.0 under negative reward, got {}",
            high.weight()
        );
    }

    #[test]
    fn eligent_ceiling_scaling_caps_at_target_sum() {
        let mut rule = EligentRule {
            threshold: 1.0,
            target_rate: 0.1,
            eta_intrinsic: 0.001,
            eligibility_trace: 0.0,
            tau_e: 1.0,
            weight: 0.5,
            sum_weights: 0.5,
            target_sum_weights: 0.8,
        };
        rule.step(true, false, 2.0, 1.0);
        assert!((rule.weight() - 0.8).abs() < 1e-6);
        assert!((rule.sum_weights - 0.8).abs() < 1e-6);
    }

    #[test]
    fn eligent_fan_in_normalization_preserves_relative_ratios() {
        let weights = [0.6_f32, 0.4, 0.2, 0.2];
        let mut fan_in: Vec<EligentRule> = weights
            .iter()
            .map(|&w| EligentRule {
                threshold: 1.0,
                target_rate: 0.1,
                eta_intrinsic: 0.001,
                eligibility_trace: 0.0,
                tau_e: 1.0,
                weight: w,
                sum_weights: w,
                target_sum_weights: 1.0,
            })
            .collect();

        normalize_eligent_fan_in(&mut fan_in, 1.0);
        let total: f32 = fan_in.iter().map(|s| s.weight).sum();
        assert!((total - 1.0).abs() < 1e-6);
        assert!(((fan_in[0].weight / fan_in[1].weight) - 1.5).abs() < 1e-5);
        assert!(((fan_in[1].weight / fan_in[2].weight) - 2.0).abs() < 1e-5);
        for synapse in &fan_in {
            assert!((synapse.sum_weights - 1.0).abs() < 1e-6);
        }

        // Below budget, weights remain unchanged while sum_weights records actual fan-in total.
        normalize_eligent_fan_in(&mut fan_in, 2.0);
        let total_after: f32 = fan_in.iter().map(|s| s.weight).sum();
        assert!((total_after - 1.0).abs() < 1e-6);
        for synapse in &fan_in {
            assert!((synapse.sum_weights - 1.0).abs() < 1e-6);
            assert!((synapse.target_sum_weights - 2.0).abs() < 1e-6);
        }
    }

    #[test]
    fn eligent_and_bcm_checkpoints_preserve_full_state_trajectory() {
        // 1. BCM checkpoint must retain activity_avg so subsequent theta_m matches uninterrupted run.
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        unsafe {
            let uninterrupted = create_rule_layer(4, 3, 0.5, 0.05, 5.0);
            let restored = create_rule_layer(4, 3, 0.5, 0.05, 5.0);
            assert!(!uninterrupted.is_null() && !restored.is_null());
            let all_on = [1_u8; 4];
            let all_off = [0_u8; 4];
            let zeros = [0.0_f32; 4];
            for _ in 0..8 {
                step_rule_layer(
                    uninterrupted,
                    all_on.as_ptr(),
                    all_on.as_ptr(),
                    zeros.as_ptr(),
                    1.0,
                );
            }
            let size = get_rule_layer_state_size(uninterrupted);
            let mut buf = vec![0_u8; size];
            assert!(get_rule_layer_state_mem(uninterrupted, buf.as_mut_ptr()));
            assert!(set_rule_layer_state_mem_checked(
                restored,
                buf.as_ptr(),
                buf.len()
            ));

            // Verify activity_avg was restored by stepping further and comparing full state.
            for _ in 0..5 {
                step_rule_layer(
                    uninterrupted,
                    all_on.as_ptr(),
                    all_off.as_ptr(),
                    zeros.as_ptr(),
                    1.0,
                );
                step_rule_layer(
                    restored,
                    all_on.as_ptr(),
                    all_off.as_ptr(),
                    zeros.as_ptr(),
                    1.0,
                );
            }
            assert_eq!(
                (&(*uninterrupted).object.rules)[0].get_state(),
                (&(*restored).object.rules)[0].get_state(),
                "BCM checkpoint lost activity_avg and diverged"
            );
            assert_eq!((&(*uninterrupted).object.rules)[0].get_state().len(), 3);
            destroy_rule_layer(uninterrupted);
            destroy_rule_layer(restored);
        }

        // 2. ELIGENT checkpoint must retain sum_weights so subsequent exhaustion matches.
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        unsafe {
            let uninterrupted = create_rule_layer(2, 0, 0.4, 0.1, 1.0);
            let restored = create_rule_layer(2, 0, 0.4, 0.1, 1.0);
            assert!(!uninterrupted.is_null() && !restored.is_null());
            // Set an explicit shared fan-in sum_weights distinct from weight on uninterrupted layer.
            let initial_state = vec![0.4_f32, 1.05, 0.3, 0.9];
            (&mut (*uninterrupted).object.rules)[0].set_state(&initial_state);
            (&mut (*uninterrupted).object.rules)[1].set_state(&initial_state);

            let size = get_rule_layer_state_size(uninterrupted);
            let mut buf = vec![0_u8; size];
            assert!(get_rule_layer_state_mem(uninterrupted, buf.as_mut_ptr()));
            assert!(set_rule_layer_state_mem_checked(
                restored,
                buf.as_ptr(),
                buf.len()
            ));

            let pre = [1_u8, 1];
            let post = [0_u8, 0];
            let rew = [0.5_f32, 0.5];
            step_rule_layer(
                uninterrupted,
                pre.as_ptr(),
                post.as_ptr(),
                rew.as_ptr(),
                1.0,
            );
            step_rule_layer(restored, pre.as_ptr(), post.as_ptr(), rew.as_ptr(), 1.0);

            assert_eq!(
                (&(*uninterrupted).object.rules)[0].get_state(),
                (&(*restored).object.rules)[0].get_state(),
                "ELIGENT checkpoint lost sum_weights and diverged"
            );
            assert_eq!((&(*uninterrupted).object.rules)[0].get_state().len(), 4);
            destroy_rule_layer(uninterrupted);
            destroy_rule_layer(restored);
        }
    }

    #[test]
    fn eligent_and_bcm_migrate_legacy_v1_checkpoints_and_reject_mismatched_widths() {
        let pack_v1 = |records: &[(u32, &[f32])]| -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"SCAL");
            out.extend_from_slice(&1_u32.to_le_bytes());
            out.extend_from_slice(&(records.len() as u32).to_le_bytes());
            for &(rule_id, vals) in records {
                out.extend_from_slice(&rule_id.to_le_bytes());
                out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
                for &v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out
        };

        // 1. Legacy v1 ELIGENT (3 floats/record, 52 bytes for 2 synapses) migrates cleanly
        //    with deterministic sum_weights = max(weight, 0.0) and re-encodes as v2 (60 bytes).
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        unsafe {
            let layer = create_rule_layer(2, 0, 0.5, 0.1, 1.0);
            assert!(!layer.is_null());
            (&mut (*layer).object.rules)[0].set_state(&[0.9, 1.2, 0.4, 0.99]);
            let v1_bytes = pack_v1(&[(0, &[0.35, 1.05, 0.2]), (0, &[0.65, 0.95, 0.1])]);
            assert_eq!(v1_bytes.len(), 52);
            assert!(set_rule_layer_state_mem_checked(
                layer,
                v1_bytes.as_ptr(),
                v1_bytes.len()
            ));
            assert_eq!(
                (&(*layer).object.rules)[0].get_state(),
                vec![0.35_f32, 1.05, 0.2, 0.35]
            );
            assert_eq!(
                (&(*layer).object.rules)[1].get_state(),
                vec![0.65_f32, 0.95, 0.1, 0.65]
            );
            assert_eq!(get_rule_layer_state_size(layer), 60);

            // Corrupt version header to v2 while keeping legacy 3-float width: must fail atomically.
            let mut bad_v2 = v1_bytes.clone();
            bad_v2[4..8].copy_from_slice(&2_u32.to_le_bytes());
            assert!(!set_rule_layer_state_mem_checked(
                layer,
                bad_v2.as_ptr(),
                bad_v2.len()
            ));
            assert_eq!(
                (&(*layer).object.rules)[0].get_state(),
                vec![0.35_f32, 1.05, 0.2, 0.35]
            );
            destroy_rule_layer(layer);
        }

        // 2. Legacy v1 BCM (2 floats/record, 44 bytes for 2 synapses) migrates cleanly
        //    with deterministic activity_avg = 0.0 (clearing any prior live activity_avg).
        // SAFETY: Test passes valid handles/buffers allocated in this test.
        unsafe {
            let layer = create_rule_layer(2, 3, 0.5, 0.05, 5.0);
            assert!(!layer.is_null());
            (&mut (*layer).object.rules)[0].set_state(&[0.8, 0.7, 0.9]);
            let v1_bytes = pack_v1(&[(3, &[0.37, 0.52]), (3, &[0.61, 0.48])]);
            assert_eq!(v1_bytes.len(), 44);
            assert!(set_rule_layer_state_mem_checked(
                layer,
                v1_bytes.as_ptr(),
                v1_bytes.len()
            ));
            assert_eq!(
                (&(*layer).object.rules)[0].get_state(),
                vec![0.37_f32, 0.52, 0.0]
            );
            assert_eq!(
                (&(*layer).object.rules)[1].get_state(),
                vec![0.61_f32, 0.48, 0.0]
            );
            assert_eq!(get_rule_layer_state_size(layer), 52);

            // v2 header with legacy 2-float width must fail atomically.
            let mut bad_v2 = v1_bytes.clone();
            bad_v2[4..8].copy_from_slice(&2_u32.to_le_bytes());
            assert!(!set_rule_layer_state_mem_checked(
                layer,
                bad_v2.as_ptr(),
                bad_v2.len()
            ));
            assert_eq!(
                (&(*layer).object.rules)[0].get_state(),
                vec![0.37_f32, 0.52, 0.0]
            );
            destroy_rule_layer(layer);
        }
    }

    #[test]
    fn ffi_rejects_unaligned_pointers_oversized_counts_and_oom_rule_layer() {
        // Unbounded allocation request must return null cleanly without aborting across FFI.
        assert!(create_rule_layer(usize::MAX, 1, 0.5, 0.1, 0.2).is_null());
        assert!(create_rule_layer(MAX_FFI_F32_ELEMENTS + 1, 1, 0.5, 0.1, 0.2).is_null());

        // Plain `[u8; 64]` arrays have alignment 1, so `+ 1` on them could land on a boundary that the
        // guards accept, and the `destroy_*`/`free_*` calls below would then free stack bytes. 16-byte
        // aligned buffers make `+ 1` congruent to 1 modulo 16, which no `f32`, `RuleHandle`,
        // `EligentRule`, `OnlineO1Synapse`, `WgpuRuleLayer` or `RuleLayerHandle` address can be.
        #[repr(align(16))]
        struct AlignedBytes([u8; 64]);
        let raw = AlignedBytes([0xAAu8; 64]);
        let mut raw_mut = AlignedBytes([0x55u8; 64]);
        // SAFETY: Adding 1 byte stays strictly inside the 64-byte buffers.
        let unaligned_f32_in = unsafe { raw.0.as_ptr().add(1) } as *const f32;
        // SAFETY: Offset by 1 byte inside 64-byte stack array.
        let unaligned_f32_out = unsafe { raw_mut.0.as_mut_ptr().add(1) } as *mut f32;
        // SAFETY: Offset by 1 byte inside 64-byte stack array.
        let unaligned_rule = unsafe { raw_mut.0.as_mut_ptr().add(1) } as *mut Held<RuleHandle>;
        // SAFETY: Offset by 1 byte inside 64-byte stack array.
        let unaligned_eligent = unsafe { raw_mut.0.as_mut_ptr().add(1) } as *mut Held<EligentRule>;
        // SAFETY: Offset by 1 byte inside 64-byte stack array.
        let unaligned_o1 = unsafe { raw_mut.0.as_mut_ptr().add(1) } as *mut Held<OnlineO1Synapse>;
        // SAFETY: Offset by 1 byte inside 64-byte stack array.
        let unaligned_wgpu = unsafe { raw_mut.0.as_mut_ptr().add(1) } as *mut Held<WgpuRuleLayer>;
        // SAFETY: Offset by 1 byte inside 64-byte stack array.
        let unaligned_layer =
            unsafe { raw_mut.0.as_mut_ptr().add(1) } as *mut Held<RuleLayerHandle>;
        assert!(!unaligned_f32_in.is_aligned());
        assert!(!unaligned_f32_out.is_aligned());
        assert!(!unaligned_rule.is_aligned());
        assert!(!unaligned_eligent.is_aligned());
        assert!(!unaligned_o1.is_aligned());
        assert!(!unaligned_wgpu.is_aligned());
        assert!(!unaligned_layer.is_aligned());

        let spikes = [1_u8, 0];
        let probs = [0.5_f32, 0.5];
        let rewards = [0.1_f32, 0.1];
        let mut weights_out = [0.25_f32, 0.25];
        let valid_rule = create_rule(1, 0.5, 0.1, 0.2);
        let valid_layer = create_rule_layer(2, 1, 0.5, 0.1, 0.2);
        assert!(!valid_rule.is_null() && !valid_layer.is_null());

        // SAFETY: Every call exercises null/alignment/bounds guards before dereferencing;
        // valid handles are allocated above and destroyed at the end of the block.
        unsafe {
            step_rule(unaligned_rule, true, true, 1.0, 1.0);
            assert!(get_rule_weight(unaligned_rule).is_nan());
            reset_rule(unaligned_rule);
            destroy_rule(unaligned_rule);

            assert_eq!(
                step_online_o1_synapse(unaligned_o1, true, true, 1).weight,
                OnlineO1Snapshot::default().weight
            );
            assert_eq!(online_o1_per_synapse_state_bits(unaligned_o1), 0);
            destroy_online_o1_synapse(unaligned_o1);

            step_learner(unaligned_eligent, true, true, 1.0, 1.0);
            destroy_learner(unaligned_eligent);

            step_rule_batched(
                valid_rule,
                spikes.as_ptr(),
                spikes.as_ptr(),
                unaligned_f32_in,
                2,
                1.0,
            );
            step_rule_batched(
                valid_rule,
                spikes.as_ptr(),
                spikes.as_ptr(),
                rewards.as_ptr(),
                MAX_FFI_F32_ELEMENTS + 1,
                1.0,
            );
            step_learner_batched(
                unaligned_eligent,
                spikes.as_ptr(),
                spikes.as_ptr(),
                rewards.as_ptr(),
                2,
                1.0,
            );

            step_wgpu_layer(
                unaligned_wgpu,
                probs.as_ptr(),
                probs.as_ptr(),
                rewards.as_ptr(),
                1.0,
            );
            get_wgpu_weights(unaligned_wgpu, weights_out.as_mut_ptr());
            assert!(!set_wgpu_weights(unaligned_wgpu, probs.as_ptr(), 2));
            set_wgpu_layer_seed(unaligned_wgpu, 7);
            reset_wgpu_layer(unaligned_wgpu);
            free_wgpu_layer(unaligned_wgpu);

            step_rule_layer(
                unaligned_layer,
                spikes.as_ptr(),
                spikes.as_ptr(),
                rewards.as_ptr(),
                1.0,
            );
            step_rule_layer(
                valid_layer,
                spikes.as_ptr(),
                spikes.as_ptr(),
                unaligned_f32_in,
                1.0,
            );
            step_rule_layer_analog(
                valid_layer,
                unaligned_f32_in,
                probs.as_ptr(),
                rewards.as_ptr(),
                1,
                1.0,
            );
            get_rule_layer_weights(unaligned_layer, weights_out.as_mut_ptr());
            get_rule_layer_weights(valid_layer, unaligned_f32_out);
            assert_eq!(weights_out, [0.25_f32, 0.25]);
            assert_eq!(get_rule_layer_state_size(unaligned_layer), 0);
            assert!(!get_rule_layer_state_mem(
                unaligned_layer,
                raw_mut.0.as_mut_ptr()
            ));
            assert!(!set_rule_layer_state_mem_checked(
                valid_layer,
                raw.0.as_ptr(),
                MAX_FFI_BYTES + 1,
            ));
            assert!(!set_rule_layer_state_mem_checked(
                unaligned_layer,
                raw.0.as_ptr(),
                16,
            ));
            destroy_rule_layer(unaligned_layer);

            // Oversized checkpoint file must be refused by load_rule_layer_batched without reading unbounded bytes.
            let oversized_path = std::env::temp_dir().join(format!(
                "scn_autolearn_oversized_{}.bin",
                std::process::id()
            ));
            let expected_size = get_rule_layer_state_size(valid_layer);
            std::fs::write(&oversized_path, vec![0xABu8; expected_size + 64]).unwrap();
            let c_path = std::ffi::CString::new(oversized_path.to_str().unwrap()).unwrap();
            assert!(!load_rule_layer_batched(valid_layer, c_path.as_ptr()));
            let _ = std::fs::remove_file(&oversized_path);

            assert_eq!(raw_mut.0, [0x55u8; 64]);
            destroy_rule(valid_rule);
            destroy_rule_layer(valid_layer);
        }
    }

    #[test]
    fn a_byte_that_is_no_flag_is_refused_before_anything_moves() {
        let (flags, other) = ([1_u8, 0, 1], [1_u8, 2, 1]);
        let rewards = [0.5_f32, 0.0, 1.0];
        // SAFETY: the three objects are live, and every array holds three elements.
        unsafe {
            let rule = create_rule(1, 0.5, 0.1, 0.02);
            let learner = create_learner(1.0, 0.1, 0.5);
            let layer = create_rule_layer(3, 1, 0.5, 0.1, 0.02);
            let step = |first: &[u8; 3], second: &[u8; 3]| {
                let (first, second, reward) = (first.as_ptr(), second.as_ptr(), rewards.as_ptr());
                [
                    step_rule_batched(rule, first, second, reward, 3, 1.0),
                    step_learner_batched(learner, first, second, reward, 3, 1.0),
                    step_rule_layer(layer, first, second, reward, 1.0),
                ]
            };
            let state = || {
                (
                    (*rule).object.as_rule_ref().get_state(),
                    (*learner).object.get_state(),
                    (&(*layer).object.rules)[0].get_state(),
                )
            };
            let before = state();
            assert_eq!(step(&other, &flags), [STATUS_REFUSED; 3]);
            assert_eq!(step(&flags, &other), [STATUS_REFUSED; 3]);
            assert_eq!(state(), before);
            assert_eq!(step(&flags, &flags), [STATUS_DONE; 3]);
            let after = state();
            assert!(after.0 != before.0 && after.1 != before.1 && after.2 != before.2);
            assert_eq!(destroy_rule(rule), STATUS_DONE);
            assert_eq!(destroy_learner(learner), STATUS_DONE);
            assert_eq!(destroy_rule_layer(layer), STATUS_DONE);
        }
    }

    #[test]
    fn a_missing_object_is_refused_and_nothing_to_release_is_done() {
        let null = std::ptr::null_mut();
        // SAFETY: every function accepts a null pointer.
        unsafe {
            assert_eq!(step_rule(null, true, true, 0.0, 1.0), STATUS_REFUSED);
            assert_eq!(reset_rule(null), STATUS_REFUSED);
            assert_eq!(destroy_rule(null), STATUS_DONE);
            assert_eq!(
                step_learner(std::ptr::null_mut(), true, true, 0.0, 1.0),
                STATUS_REFUSED
            );
            assert_eq!(destroy_learner(std::ptr::null_mut()), STATUS_DONE);
            assert_eq!(destroy_online_o1_synapse(std::ptr::null_mut()), STATUS_DONE);
            assert_eq!(reset_rule_layer(std::ptr::null_mut()), STATUS_REFUSED);
            assert_eq!(destroy_rule_layer(std::ptr::null_mut()), STATUS_DONE);
            assert_eq!(free_wgpu_layer(std::ptr::null_mut()), STATUS_DONE);
        }
    }

    /// Leave an object as a panic inside a change leaves it.
    unsafe fn panic_during_a_change<T>(object: *mut Held<T>) {
        let ended = contained(false, || {
            // SAFETY: the caller owns a live object.
            let _change = unsafe { &mut *object }.change().expect("not failed yet");
            panic!("the change of the test ends here");
        });
        assert!(!ended);
    }

    #[test]
    fn an_object_answers_every_call_with_its_panic_until_it_is_reset() {
        let (flags, numbers) = ([1_u8], [0.5_f32]);
        let mut weight = [0.0_f32];
        // SAFETY: the objects are live until they are destroyed, and each array holds one element.
        unsafe {
            let rule = create_rule(1, 0.5, 0.1, 0.02);
            panic_during_a_change(rule);
            assert_eq!(step_rule(rule, true, true, 0.0, 1.0), STATUS_PANICKED);
            let flag = flags.as_ptr();
            let batch = step_rule_batched(rule, flag, flag, numbers.as_ptr(), 1, 1.0);
            assert_eq!(batch, STATUS_PANICKED);
            assert!(get_rule_weight(rule).is_nan());
            assert_eq!(reset_rule(rule), STATUS_DONE);
            assert_eq!(get_rule_weight(rule), 0.5);
            assert_eq!(destroy_rule(rule), STATUS_DONE);

            let learner = create_learner(1.0, 0.1, 0.5);
            panic_during_a_change(learner);
            assert_eq!(step_learner(learner, true, true, 0.0, 1.0), STATUS_PANICKED);
            let batch = step_learner_batched(learner, flag, flag, numbers.as_ptr(), 1, 1.0);
            assert_eq!(batch, STATUS_PANICKED);
            assert_eq!(destroy_learner(learner), STATUS_DONE);

            let synapse = create_online_o1_synapse(8, 8, 4, 2, 2, 100);
            assert!(online_o1_per_synapse_state_bits(synapse) > 0);
            panic_during_a_change(synapse);
            let snapshot = step_online_o1_synapse(synapse, true, true, 1);
            assert_eq!(snapshot.weight, OnlineO1Snapshot::default().weight);
            assert_eq!(online_o1_per_synapse_state_bits(synapse), 0);
            assert_eq!(destroy_online_o1_synapse(synapse), STATUS_DONE);

            let layer = create_rule_layer(1, 1, 0.5, 0.1, 0.02);
            let size = get_rule_layer_state_size(layer);
            let mut saved = vec![0_u8; size];
            assert!(get_rule_layer_state_mem(layer, saved.as_mut_ptr()));
            panic_during_a_change(layer);
            let number = numbers.as_ptr();
            let answers = [
                step_rule_layer(layer, flag, flag, number, 1.0),
                step_rule_layer_analog(layer, number, number, number, 1, 1.0),
                get_rule_layer_weights(layer, weight.as_mut_ptr()),
            ];
            assert_eq!(answers, [STATUS_PANICKED; 3]);
            assert_eq!(get_rule_layer_state_size(layer), 0);
            assert!(!get_rule_layer_state_mem(layer, saved.as_mut_ptr()));
            assert!(!set_rule_layer_state_mem_checked(
                layer,
                saved.as_ptr(),
                size
            ));
            assert_eq!(reset_rule_layer(layer), STATUS_DONE);
            assert_eq!(
                get_rule_layer_weights(layer, weight.as_mut_ptr()),
                STATUS_DONE
            );
            assert_eq!(weight, [0.5]);
            assert_eq!(destroy_rule_layer(layer), STATUS_DONE);
        }
    }

    #[test]
    fn a_missing_array_is_refused() {
        let numbers = [0.5_f32];
        let (number, no_number) = (numbers.as_ptr(), std::ptr::null());
        // SAFETY: the layer is live, and a null pointer is refused before it is followed.
        unsafe {
            let layer = create_rule_layer(1, 1, 0.5, 0.1, 0.02);
            let no_flags = std::ptr::null();
            let answers = [
                step_rule_layer(layer, no_flags, no_flags, number, 1.0),
                step_rule_layer_analog(layer, number, number, no_number, 1, 1.0),
                step_rule_layer_analog(layer, number, number, [f32::NAN].as_ptr(), 1, 1.0),
                get_rule_layer_weights(layer, std::ptr::null_mut()),
            ];
            assert_eq!(answers, [STATUS_REFUSED; 4]);
            assert_eq!(destroy_rule_layer(layer), STATUS_DONE);
        }
    }

    #[test]
    fn a_fixed_point_step_answers_with_its_state() {
        // SAFETY: the synapse is live until it is destroyed.
        unsafe {
            let synapse = create_online_o1_synapse(16, 12, 8, 4, 4, 0);
            let snapshot = step_online_o1_synapse(synapse, true, true, 1);
            assert_eq!((snapshot.weight, snapshot.pre_trace), (2047 >> 4, 4095));
            assert_eq!(online_o1_per_synapse_state_bits(synapse), 16 + 3 * 12);
            assert_eq!(destroy_online_o1_synapse(synapse), STATUS_DONE);
        }
    }

    #[test]
    fn a_layer_goes_through_a_file_and_the_older_state_function() {
        let folder = std::env::temp_dir().join(format!("sc_learning_{}", std::process::id()));
        std::fs::create_dir(&folder).unwrap();
        let path = std::ffi::CString::new(folder.join("layer").to_str().unwrap()).unwrap();
        // SAFETY: both layers are live, and the buffer has the size that the layer states.
        unsafe {
            let saved = create_rule_layer(2, 1, 0.25, 0.1, 0.02);
            let restored = create_rule_layer(2, 1, 0.75, 0.1, 0.02);
            assert!(save_rule_layer_batched(saved, path.as_ptr()));
            assert!(load_rule_layer_batched(restored, path.as_ptr()));
            let mut weights = [0.0_f32; 2];
            assert_eq!(
                get_rule_layer_weights(restored, weights.as_mut_ptr()),
                STATUS_DONE
            );
            assert_eq!(weights, [0.25; 2]);

            let other = create_rule_layer(2, 1, 0.75, 0.1, 0.02);
            let mut state = vec![0_u8; get_rule_layer_state_size(other)];
            assert!(get_rule_layer_state_mem(other, state.as_mut_ptr()));
            assert!(set_rule_layer_state_mem(saved, state.as_ptr()));
            assert_eq!(
                get_rule_layer_weights(saved, weights.as_mut_ptr()),
                STATUS_DONE
            );
            assert_eq!(weights, [0.75; 2]);
            for layer in [saved, restored, other] {
                assert_eq!(destroy_rule_layer(layer), STATUS_DONE);
            }
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    #[ignore = "requires a graphics adapter; run by the explicit adapter gate"]
    fn a_graphics_layer_answers_through_the_c_interface() {
        assert!(wgpu_storage_bytes() >= 8);
        let (zero, one, wrong) = ([0.0_f32; 2], [1.0_f32; 2], [2.0_f32; 2]);
        let none = std::ptr::null();
        let mut weights = [0.0_f32; 2];
        // SAFETY: both layers are live, and every array holds two numbers.
        unsafe {
            let plain = create_wgpu_layer(2, 1, 0.1, 0.05, 20.0, 20.0, 20.0, 1.0);
            assert_eq!(get_wgpu_weights(plain, weights.as_mut_ptr()), STATUS_DONE);
            assert_eq!(weights, [0.5; 2]);
            assert_eq!(free_wgpu_layer(plain), STATUS_DONE);

            let layer = create_wgpu_layer_with_weight(2, 1, 0.25, 0.1, 0.05, 20.0, 20.0, 20.0, 1.0);
            let step = |before: &[f32; 2], after: &[f32; 2]| {
                step_wgpu_layer(layer, before.as_ptr(), after.as_ptr(), none, 1.0)
            };
            assert_eq!(set_wgpu_layer_seed(layer, 7), STATUS_DONE);
            assert_eq!(step(&wrong, &zero), STATUS_REFUSED);
            assert_eq!(step(&one, &zero), STATUS_DONE);
            assert_eq!(step(&zero, &one), STATUS_DONE);
            assert_eq!(get_wgpu_weights(layer, weights.as_mut_ptr()), STATUS_DONE);
            assert!(weights[0] > 0.25 && weights[0] == weights[1]);
            assert!(set_wgpu_weights(layer, one.as_ptr(), 2));

            panic_during_a_change(layer);
            assert_eq!(step(&one, &zero), STATUS_PANICKED);
            assert_eq!(set_wgpu_layer_seed(layer, 7), STATUS_PANICKED);
            assert_eq!(
                get_wgpu_weights(layer, weights.as_mut_ptr()),
                STATUS_PANICKED
            );
            assert!(!set_wgpu_weights(layer, zero.as_ptr(), 2));
            assert_eq!(reset_wgpu_layer(layer), STATUS_DONE);
            assert_eq!(get_wgpu_weights(layer, weights.as_mut_ptr()), STATUS_DONE);
            assert_eq!(weights, one);
            assert_eq!(free_wgpu_layer(layer), STATUS_DONE);
        }
    }
}
