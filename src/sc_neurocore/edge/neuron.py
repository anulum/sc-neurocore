# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC-Domain Spiking Neurons (ported from tinysc_riscv/neuron.rs)

"""LIF and Izhikevich spiking neurons operating in the SC domain.

Membrane potential is tracked as a popcount accumulator (integer, no FPU).
This mirrors the bare-metal implementation for RISC-V targets where
floating-point is unavailable or expensive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .bitstream import popcount_slice

#: The factor 0.04 of the quadratic term, with 18 fractional bits.
_QUADRATIC_Q18 = 10486
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _saturate(value: int) -> int:
    """Return the nearest signed 32-bit number, as the device stores it."""
    return max(_INT32_MIN, min(_INT32_MAX, value))


@dataclass
class LifNeuron:
    """Leaky Integrate-and-Fire neuron (SC domain, integer arithmetic).

    Membrane potential = running popcount of input bitstream.
    Leak = right-shift per tick (exponential decay).
    Fires when potential exceeds threshold.
    """

    threshold: int = 512
    leak_shift: int = 3
    membrane: int = 0
    spike_count: int = 0

    def tick(self, input_words: list[int]) -> bool:
        """Process one timestep, return True if spike fired."""
        excitation = popcount_slice(input_words)
        self.membrane += excitation
        self.membrane -= self.membrane >> self.leak_shift
        if self.membrane >= self.threshold:
            self.membrane = 0
            self.spike_count += 1
            return True
        return False

    def reset(self) -> None:
        """Empty the membrane and count from 0."""
        self.membrane = 0
        self.spike_count = 0


@dataclass
class IzhikevichNeuron:
    """Izhikevich neuron with integer SC-domain dynamics.

    Uses fixed-point arithmetic (Q16.16) to avoid floating-point.
    Supports regular spiking, fast spiking, chattering, and intrinsic burst.

    One tick is an explicit Euler step of 1/256 ms of the published model,
    dv/dt = 0.04 v^2 + 5 v + 140 - u + I and du/dt = a (b v - u), and both
    changes are rounded to the nearest Q16.16 number. The state is held in
    signed 32-bit numbers that stop at their limits. The struct of the same
    name in ``crates/tinysc_riscv`` takes the same steps on a device.
    """

    a_q16: int = 1311  # 0.02 in Q16.16
    b_q16: int = 13107  # 0.2 in Q16.16
    c_q16: int = -4259840  # -65.0 in Q16.16
    d_q16: int = 524288  # 8.0 in Q16.16
    v_q16: int = -4259840  # -65.0
    u_q16: int = -917504  # -14.0

    spike_count: int = 0
    _q16_one: int = field(default=65536, repr=False)

    def tick(self, input_current_q16: int) -> bool:
        """Advance the neuron by 1/256 ms and return True on a spike."""
        v = self.v_q16
        u = self.u_q16

        quadratic = ((v * v >> 16) * _QUADRATIC_Q18) >> 18
        dv = quadratic + 5 * v + (140 << 16) - u + input_current_q16
        du = self.a_q16 * ((self.b_q16 * v >> 16) - u)
        self.v_q16 = _saturate(v + ((dv + (1 << 7)) >> 8))
        self.u_q16 = _saturate(u + ((du + (1 << 23)) >> 24))

        if self.v_q16 >= (30 << 16):
            self.v_q16 = self.c_q16
            self.u_q16 = _saturate(self.u_q16 + self.d_q16)
            self.spike_count += 1
            return True
        return False

    def reset(self) -> None:
        """Return to the reset potential and the first recovery value, and count from 0."""
        self.v_q16 = self.c_q16
        self.u_q16 = -917504
        self.spike_count = 0

    @classmethod
    def regular_spiking(cls) -> IzhikevichNeuron:
        """Return a neuron with a = 0.02, b = 0.2, c = -65 and d = 8."""
        return cls(a_q16=1311, b_q16=13107, c_q16=-4259840, d_q16=524288)

    @classmethod
    def fast_spiking(cls) -> IzhikevichNeuron:
        """Return a neuron with a = 0.1, b = 0.2, c = -65 and d = 2."""
        return cls(a_q16=6554, b_q16=13107, c_q16=-4259840, d_q16=131072)

    @classmethod
    def chattering(cls) -> IzhikevichNeuron:
        """Return a neuron with a = 0.02, b = 0.2, c = -50 and d = 2."""
        return cls(a_q16=1311, b_q16=13107, c_q16=-3276800, d_q16=131072)

    @classmethod
    def intrinsic_burst(cls) -> IzhikevichNeuron:
        """Return a neuron with a = 0.02, b = 0.2, c = -55 and d = 4."""
        return cls(a_q16=1311, b_q16=13107, c_q16=-3604480, d_q16=262144)
