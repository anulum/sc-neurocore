// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — tinySC Spiking Neuron Models (no_std)

//! LIF and Izhikevich spiking neurons for SC-domain inference.
//!
//! Operates on `u32`-packed bitstream slices. Membrane potential is
//! tracked as a `u16` popcount accumulator — no floating-point needed.

use crate::bitstream;

/// Leaky Integrate-and-Fire neuron (SC domain).
///
/// Membrane potential = running popcount of input bitstream.
/// Leak = right-shift per tick (exponential decay).
/// Fires when potential exceeds `threshold`.
pub struct LifNeuron {
    pub potential: u32,
    pub threshold: u32,
    pub leak_shift: u8,
    pub refractory_ticks: u8,
    remaining_refractory: u8,
}

impl LifNeuron {
    /// Create a new LIF neuron.
    ///
    /// - `threshold`: popcount level that triggers a spike.
    /// - `leak_shift`: right-shift applied per tick (1 = halve, 2 = quarter, etc.).
    /// - `refractory`: number of ticks after spike during which neuron cannot fire.
    pub const fn new(threshold: u32, leak_shift: u8, refractory: u8) -> Self {
        Self {
            potential: 0,
            threshold,
            leak_shift,
            refractory_ticks: refractory,
            remaining_refractory: 0,
        }
    }

    /// Feed one packed bitstream tick into the neuron. Returns `true` if spike.
    #[inline]
    pub fn tick(&mut self, input_words: &[u32]) -> bool {
        if self.remaining_refractory > 0 {
            self.remaining_refractory -= 1;
            return false;
        }

        let excitation = bitstream::popcount_slice(input_words);
        self.potential = self.potential.wrapping_add(excitation);
        self.potential >>= self.leak_shift;

        if self.potential >= self.threshold {
            self.potential = 0;
            self.remaining_refractory = self.refractory_ticks;
            true
        } else {
            false
        }
    }

    /// Reset neuron state.
    #[inline]
    pub fn reset(&mut self) {
        self.potential = 0;
        self.remaining_refractory = 0;
    }
}

/// The factor 0.04 of the quadratic term, with 18 fractional bits.
const QUADRATIC_Q18: i64 = 10_486;

/// The nearest `i32`.
fn saturate(value: i64) -> i32 {
    value.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Izhikevich neuron in Q16.16 fixed-point arithmetic, no FPU required.
///
/// One tick is an explicit Euler step of 1/256 ms of the published model,
/// `dv/dt = 0.04 v^2 + 5 v + 140 - u + I` and `du/dt = a (b v - u)`, and
/// both changes are rounded to the nearest Q16.16 number. Products need 64
/// bits; the state stops at the limits of an `i32`. The Python class
/// `sc_neurocore.edge.IzhikevichNeuron` takes the same steps.
pub struct IzhikevichNeuron {
    pub v: i32,         // Q16.16 membrane voltage in millivolts
    pub u: i32,         // Q16.16 recovery variable
    pub a: i32,         // Q16.16 time scale of u
    pub b: i32,         // Q16.16 sensitivity of u to v
    pub c: i32,         // Q16.16 after-spike reset of v
    pub d: i32,         // Q16.16 after-spike step of u
    pub threshold: i32, // Q16.16 spike threshold
}

impl IzhikevichNeuron {
    /// Recovery variable of a new neuron, -14.0.
    const FIRST_U: i32 = -14 << 16;

    const fn preset(a: i32, c: i32, d: i32) -> Self {
        Self {
            v: -65 << 16,
            u: Self::FIRST_U,
            a,
            b: 13_107, // 0.2
            c: c << 16,
            d: d << 16,
            threshold: 30 << 16,
        }
    }

    /// Regular spiking (RS) preset: a = 0.02, b = 0.2, c = -65, d = 8.
    pub const fn regular_spiking() -> Self {
        Self::preset(1_311, -65, 8)
    }

    /// Fast spiking (FS) preset: a = 0.1, b = 0.2, c = -65, d = 2.
    pub const fn fast_spiking() -> Self {
        Self::preset(6_554, -65, 2)
    }

    /// Step the neuron with SC-domain input (popcount as current).
    ///
    /// `input_popcount`: popcount of the incoming bitstream tick; a current
    /// above 32,767 counts as 32,767. Returns `true` on spike.
    #[inline]
    pub fn tick(&mut self, input_popcount: u32) -> bool {
        self.tick_current((input_popcount.min(32_767) << 16) as i32)
    }

    /// Step the neuron by 1/256 ms with a current in Q16.16. Returns `true` on spike.
    #[inline]
    pub fn tick_current(&mut self, current: i32) -> bool {
        let (v, u) = (i64::from(self.v), i64::from(self.u));

        let quadratic = (((v * v) >> 16) * QUADRATIC_Q18) >> 18;
        let dv = quadratic + 5 * v + (140 << 16) - u + i64::from(current);
        // A product beyond 64 bits stays at the limit, as the state after it does.
        let du = i64::from(self.a).saturating_mul(((i64::from(self.b) * v) >> 16) - u);
        self.v = saturate(v + ((dv + (1 << 7)) >> 8));
        self.u = saturate(u + (du.saturating_add(1 << 23) >> 24));

        if self.v >= self.threshold {
            self.v = self.c;
            self.u = self.u.saturating_add(self.d);
            true
        } else {
            false
        }
    }

    /// Return to the reset potential and the first recovery value.
    pub fn reset(&mut self) {
        self.v = self.c;
        self.u = Self::FIRST_U;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lif_no_spike_below_threshold() {
        let mut n = LifNeuron::new(100, 0, 0);
        let input = [0x0000_000Fu32]; // 4 ones
        assert!(!n.tick(&input));
    }

    #[test]
    fn test_lif_spike_above_threshold() {
        let mut n = LifNeuron::new(10, 0, 0);
        let input = [u32::MAX]; // 32 ones
        assert!(n.tick(&input));
        assert_eq!(n.potential, 0, "potential should reset after spike");
    }

    #[test]
    fn test_lif_refractory() {
        let mut n = LifNeuron::new(10, 0, 2);
        let input = [u32::MAX];
        assert!(n.tick(&input));
        assert!(!n.tick(&input), "should be in refractory");
        assert!(!n.tick(&input), "still in refractory");
        assert!(n.tick(&input), "refractory over");
    }

    #[test]
    fn test_lif_leak() {
        let mut n = LifNeuron::new(1000, 1, 0);
        let input = [0x0000_00FFu32]; // 8 ones
        n.tick(&input);
        assert!(
            n.potential < 8,
            "leak should reduce potential: {}",
            n.potential
        );
    }

    #[test]
    fn test_lif_reset() {
        let mut n = LifNeuron::new(10, 0, 0);
        n.potential = 999;
        n.remaining_refractory = 5;
        n.reset();
        assert_eq!(n.potential, 0);
        assert_eq!(n.remaining_refractory, 0);
    }

    #[test]
    fn test_izh_regular_spiking_creation() {
        let n = IzhikevichNeuron::regular_spiking();
        assert_eq!((n.v, n.c, n.d), (-65 << 16, -65 << 16, 8 << 16));
        assert_eq!(n.threshold, 30 << 16);
    }

    #[test]
    fn test_izh_fast_spiking_creation() {
        let n = IzhikevichNeuron::fast_spiking();
        assert!(n.a > IzhikevichNeuron::regular_spiking().a);
    }

    #[test]
    fn test_izh_spike_on_high_input() {
        let mut n = IzhikevichNeuron::regular_spiking();
        let mut spiked = false;
        for _ in 0..500 {
            if n.tick(200) {
                spiked = true;
                break;
            }
        }
        assert!(spiked, "should spike under sustained high input");
    }

    #[test]
    fn test_izh_reset() {
        let mut n = IzhikevichNeuron::regular_spiking();
        n.v = 1000;
        n.u = 1000;
        n.reset();
        assert_eq!((n.v, n.u), (-65 << 16, -14 << 16));
    }

    /// Without a current the neuron settles at the stable point of the model, v = -70 and u = -14.
    #[test]
    fn izhikevich_rests_without_input() {
        for mut n in [
            IzhikevichNeuron::regular_spiking(),
            IzhikevichNeuron::fast_spiking(),
        ] {
            assert!((0..256 * 300).all(|_| !n.tick(0)));
            assert!((n.v - (-70 << 16)).abs() < 1 << 13, "v = {}", n.v);
            assert!((n.u - (-14 << 16)).abs() < 1 << 13, "u = {}", n.u);
        }
    }

    /// The largest currents end at the limits of the state instead of a wrapped number.
    #[test]
    fn izhikevich_state_stops_at_its_limits() {
        let mut n = IzhikevichNeuron::regular_spiking();
        assert!(
            n.tick(u32::MAX),
            "the largest current adds 128 mV in one tick"
        );
        n.v = i32::MAX - 1;
        n.u = i32::MAX - 1;
        assert!(n.tick_current(i32::MAX));
        assert_eq!((n.v, n.u), (n.c, i32::MAX));
        n.v = -100 << 16;
        n.u = i32::MIN;
        n.a = i32::MAX;
        n.b = i32::MAX;
        n.tick_current(i32::MIN);
        assert_eq!(n.u, i32::MIN);
    }
}
