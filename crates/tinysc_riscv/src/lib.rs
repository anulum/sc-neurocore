// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — TinySC RISC-V Runtime
// Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)

//! # tinySC — Bare-Metal RISC-V Stochastic Computing Runtime
//!
//! A `no_std` runtime that brings the full SC-NeuroCore engine to
//! RV32/RV64 MCUs with optional RVV SIMD and custom popcount instructions.
//!
//! ## Modules
//!
//! - [`bitstream`]: Packed u32-word SC arithmetic (AND, MUX, popcount, SCC)
//! - [`lfsr`]: Deterministic LFSR-16 encoder (bit-compatible with core_engine)
//! - [`neuron`]: LIF and Izhikevich neurons (SC-domain, no FPU)
//! - [`network`]: Fixed-capacity NetworkRunner (stack-only, no heap)
//! - [`ecc`]: Hamming(7,4) ECC (bit-compatible with ScDoctor)
//! - [`deploy`]: Board configuration + linker script generator
//!
//! ## Failures
//!
//! The C function [`tinysc_process_step`] catches no panic and answers with no status. Without the
//! standard library there is nothing to catch one with, and the release profile ends the program at
//! a panic. A refused pointer or length gives an empty spike mask.
//!
//! ## Feature flags
//!
//! The default feature set is empty. The library uses no heap allocator.
//! - `rvv` is reserved for vector support.
//! - `custom-popcount` selects the platform-specific CSR pair on RV32 and RV64.
//!   Enable it only on boards implementing those registers. Host tests on other
//!   architectures use the portable population count.

#![cfg_attr(not(test), no_std)]

pub mod bitstream;
pub mod deploy;
pub mod ecc;
pub mod edge;
pub mod lfsr;
pub mod network;
pub mod neuron;
pub mod power;
pub mod sobol;
pub mod telemetry;
pub mod weights;

// ── Legacy API (preserved for backward compatibility) ───────────────

/// Fixed-point Q16.16 LIF neuron (original tinySC API).
pub struct TinyLIF {
    pub v: i32,         // Fixed-point Q16.16
    pub threshold: i32, // Fixed-point Q16.16
    pub leak: i32,      // Fixed-point Q0.16 (unsigned)
}

impl TinyLIF {
    #[inline(always)]
    pub fn step(&mut self, input: i32) -> bool {
        let decayed_v = ((self.v as i64 * self.leak as i64) >> 16) as i32;
        self.v = decayed_v.saturating_add(input);

        if self.v >= self.threshold {
            self.v = 0;
            return true;
        }
        false
    }
}

/// Const-generic network runner (original tinySC API).
pub struct LegacyNetworkRunner<const N: usize> {
    pub neurons: [TinyLIF; N],
}

impl<const N: usize> LegacyNetworkRunner<N> {
    pub fn new(threshold: i32, leak: i32) -> Self {
        let neurons = core::array::from_fn(|_| TinyLIF {
            v: 0,
            threshold,
            leak,
        });
        Self { neurons }
    }

    pub fn process_layer(&mut self, inputs: &[i32]) -> [bool; N] {
        let acc = inputs.iter().copied().fold(0i32, i32::saturating_add);
        let mut outputs = [false; N];
        for (neuron, output) in self.neurons.iter_mut().zip(outputs.iter_mut()) {
            *output = neuron.step(acc);
        }
        outputs
    }
}

/// Q16.16 fixed-point representation of `1.0` used as the unit firing threshold.
pub const TINYSC_Q16_UNIT_THRESHOLD: i32 = 1 << 16;

/// C-FFI entry point for single-step stateless Q16.16 LIF evaluation.
///
/// Evaluates up to the first 32 Q16.16 input currents against a unit-threshold
/// (`65536` = `1.0` in Q16.16) [`TinyLIF`] neuron and returns a 32-bit spike
/// bitmask where bit `i` is set iff channel `i` fires. Returns `0` without
/// dereferencing memory when `input_ptr` is null, unaligned for `i32`,
/// `n_inputs == 0`, or `n_inputs` exceeds `isize::MAX / size_of::<i32>()`.
///
/// # Safety
///
/// When `input_ptr` is non-null, aligned for `i32`, and `n_inputs` is in
/// `1..=(isize::MAX as usize) / core::mem::size_of::<i32>()`, the caller must
/// guarantee that `input_ptr` points to at least `n_inputs.min(32)` readable,
/// initialised, contiguous `i32` values for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn tinysc_process_step(input_ptr: *const i32, n_inputs: usize) -> u32 {
    if input_ptr.is_null()
        || n_inputs == 0
        || !(input_ptr as usize).is_multiple_of(core::mem::align_of::<i32>())
        || n_inputs > (isize::MAX as usize) / core::mem::size_of::<i32>()
    {
        return 0;
    }

    let count = n_inputs.min(u32::BITS as usize);
    // SAFETY: `input_ptr` is non-null and aligned for `i32`, `count <= 32`
    // fits within `isize::MAX` bytes, and the caller upholds the documented
    // `# Safety` precondition that `count` contiguous `i32` values are readable.
    let inputs = unsafe { core::slice::from_raw_parts(input_ptr, count) };
    let mut spike_mask = 0u32;
    for (idx, &current) in inputs.iter().enumerate() {
        let mut neuron = TinyLIF {
            v: 0,
            threshold: TINYSC_Q16_UNIT_THRESHOLD,
            leak: TINYSC_Q16_UNIT_THRESHOLD,
        };
        if neuron.step(current) {
            spike_mask |= 1u32 << idx;
        }
    }
    spike_mask
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lif(threshold: i32, leak: i32) -> TinyLIF {
        TinyLIF {
            v: 0,
            threshold,
            leak,
        }
    }

    #[test]
    fn test_subthreshold_no_spike() {
        let mut n = lif(65536, 32768);
        assert!(!n.step(32768));
        assert_eq!(n.v, 32768);
    }

    #[test]
    fn test_threshold_fires() {
        let mut n = lif(65536, 65536);
        assert!(!n.step(32768));
        assert!(n.step(32768));
    }

    #[test]
    fn test_reset_to_zero() {
        let mut n = lif(65536, 65536);
        n.v = 65535;
        assert!(n.step(10));
        assert_eq!(n.v, 0);
    }

    #[test]
    fn test_decay_halves_potential() {
        let mut n = lif(i32::MAX, 32768);
        n.step(65536);
        assert_eq!(n.v, 65536);
        n.step(0);
        assert_eq!(n.v, 32768);
        n.step(0);
        assert_eq!(n.v, 16384);
    }

    #[test]
    fn test_zero_leak_kills_memory() {
        let mut n = lif(i32::MAX, 0);
        n.step(65536);
        assert_eq!(n.v, 65536);
        n.step(0);
        assert_eq!(n.v, 0);
    }

    #[test]
    fn test_negative_input() {
        let mut n = lif(65536, 65536);
        n.step(32768);
        n.step(-32768);
        assert_eq!(n.v, 0);
    }

    #[test]
    fn test_overflow_safety() {
        let mut n = lif(i32::MAX, 65536);
        n.v = i32::MAX - 1;
        let fired = n.step(100);
        assert!(fired);
        assert_eq!(n.v, 0);
    }

    #[test]
    fn test_legacy_network_runner_new() {
        let runner: LegacyNetworkRunner<4> = LegacyNetworkRunner::new(65536, 32768);
        for neuron in &runner.neurons {
            assert_eq!(neuron.v, 0);
            assert_eq!(neuron.threshold, 65536);
            assert_eq!(neuron.leak, 32768);
        }
    }

    #[test]
    fn test_legacy_network_runner_process_layer() {
        let mut runner: LegacyNetworkRunner<3> = LegacyNetworkRunner::new(65536, 65536);
        let inputs = [65536i32];
        let out = runner.process_layer(&inputs);
        assert_eq!(out, [true, true, true]);
    }

    #[test]
    fn test_legacy_network_runner_subthreshold_layer() {
        let mut runner: LegacyNetworkRunner<2> = LegacyNetworkRunner::new(65536, 32768);
        let inputs = [16384i32];
        let out = runner.process_layer(&inputs);
        assert_eq!(out, [false, false]);
    }

    #[test]
    fn test_legacy_network_runner_process_layer_saturates_overflow() {
        let mut pos_runner: LegacyNetworkRunner<2> = LegacyNetworkRunner::new(i32::MAX, 65536);
        let pos_out = pos_runner.process_layer(&[i32::MAX, 1024]);
        assert_eq!(pos_out, [true, true]);

        let mut neg_runner: LegacyNetworkRunner<2> = LegacyNetworkRunner::new(65536, 65536);
        let neg_out = neg_runner.process_layer(&[i32::MIN, -1024]);
        assert_eq!(neg_out, [false, false]);
        assert_eq!(neg_runner.neurons[0].v, i32::MIN);
        assert_eq!(neg_runner.neurons[1].v, i32::MIN);
    }

    #[test]
    fn test_tinysc_process_step_guards_invalid_inputs() {
        let sample = [TINYSC_Q16_UNIT_THRESHOLD; 4];
        // SAFETY: null pointer, zero length, misaligned pointer, and overflowing
        // count are all guarded before any slice construction or memory read.
        unsafe {
            assert_eq!(tinysc_process_step(core::ptr::null(), 4), 0);
            assert_eq!(tinysc_process_step(sample.as_ptr(), 0), 0);
            let unaligned = (sample.as_ptr() as *const u8).add(1) as *const i32;
            assert_eq!(tinysc_process_step(unaligned, 1), 0);
            assert_eq!(tinysc_process_step(sample.as_ptr(), usize::MAX), 0);
        }
    }

    #[test]
    fn test_tinysc_process_step_computes_q16_spike_bitmask() {
        let inputs = [
            TINYSC_Q16_UNIT_THRESHOLD,
            0,
            TINYSC_Q16_UNIT_THRESHOLD + 4096,
            -TINYSC_Q16_UNIT_THRESHOLD,
            TINYSC_Q16_UNIT_THRESHOLD - 1,
            i32::MAX,
        ];
        // SAFETY: `inputs` is aligned and valid for `inputs.len()` reads.
        let mask = unsafe { tinysc_process_step(inputs.as_ptr(), inputs.len()) };
        assert_eq!(mask, 0b10_0101);
    }

    #[test]
    fn test_tinysc_process_step_clamps_to_32_channels() {
        let all_fire = [TINYSC_Q16_UNIT_THRESHOLD; 40];
        // SAFETY: `all_fire` is aligned and valid for 40 contiguous `i32` reads.
        let mask = unsafe { tinysc_process_step(all_fire.as_ptr(), all_fire.len()) };
        assert_eq!(mask, u32::MAX);
    }
}
