# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Triplet STDP (Pfister & Gerstner 2006)

"""Triplet STDP: extends pair-based STDP with triplet interactions.

Pfister & Gerstner, J. Neurosci. 26(38):9673-9682, 2006.

The triplet rule uses four traces (r1, r2, o1, o2) to capture
pre-post-post and pre-pre-post interactions. This explains:
- Rate-dependence of LTP/LTD
- The BCM crossover frequency
- Frequency-dependent pairing protocols

    from sc_neurocore.synapses.triplet_stdp import TripletSTDP

    synapse = TripletSTDP(tau_plus=16.8, tau_minus=33.7,
                          tau_x=101.0, tau_y=125.0)
    for t in range(1000):
        synapse.step(pre_spike=..., post_spike=..., dt=1.0)
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class TripletSTDP:
    """Triplet STDP synapse (Pfister-Gerstner 2006).

    The defaults are the paper's fit to the visual cortex: Table 3, all-to-all interactions, full
    model. With them a single pair hardly potentiates; potentiation needs an earlier postsynaptic
    spike, so it grows with the rate of the pairs.

    Attributes
    ----------
    tau_plus : float, default=16.8
        Time constant of the fast presynaptic trace (ms).
    tau_minus : float, default=33.7
        Time constant of the fast postsynaptic trace (ms).
    tau_x : float, default=101.0
        Time constant of the slow presynaptic trace (ms).
    tau_y : float, default=125.0
        Time constant of the slow postsynaptic trace (ms).
    a2_plus : float, default=5e-10
        Amplitude of the potentiation by a pair.
    a3_plus : float, default=6.2e-3
        Amplitude of the potentiation by a triplet.
    a2_minus : float, default=7.0e-3
        Amplitude of the depression by a pair.
    a3_minus : float, default=2.3e-4
        Amplitude of the depression by a triplet.
    w_min : float, default=0.0
        Smallest weight.
    w_max : float, default=1.0
        Largest weight.
    weight : float, default=0.5
        Weight of the synapse.
    """

    tau_plus: float = 16.8
    tau_minus: float = 33.7
    tau_x: float = 101.0
    tau_y: float = 125.0
    a2_plus: float = 5e-10
    a3_plus: float = 6.2e-3
    a2_minus: float = 7.0e-3
    a3_minus: float = 2.3e-4
    w_min: float = 0.0
    w_max: float = 1.0
    weight: float = 0.5

    def __post_init__(self) -> None:
        """Check the parameters and start without earlier spikes."""
        for name in ("tau_plus", "tau_minus", "tau_x", "tau_y"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        for name in ("a2_plus", "a3_plus", "a2_minus", "a3_minus", "w_min", "w_max", "weight"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")

        for name in ("a2_plus", "a3_plus", "a2_minus", "a3_minus"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")

        if self.w_min > self.w_max:
            raise ValueError("w_min must be less than or equal to w_max")
        if not (self.w_min <= self.weight <= self.w_max):
            raise ValueError("weight must be within [w_min, w_max]")

        self.r1 = 0.0  # fast pre-synaptic trace
        self.r2 = 0.0  # slow pre-synaptic trace
        self.o1 = 0.0  # fast post-synaptic trace
        self.o2 = 0.0  # slow post-synaptic trace

    def step(self, pre_spike: bool, post_spike: bool, dt: float = 1.0) -> float:
        """Advance one time step.

        Parameters
        ----------
        pre_spike : bool
            Whether the presynaptic neuron spikes at the end of the step.
        post_spike : bool
            Whether the postsynaptic neuron spikes at the end of the step.
        dt : float, default=1.0
            Time step (ms).

        Returns
        -------
        float
            Updated weight.

        Raises
        ------
        TypeError
            If a spike is not a ``bool``.
        ValueError
            If the time step is not finite and positive.
        """
        if type(pre_spike) is not bool or type(post_spike) is not bool:
            raise TypeError("pre_spike and post_spike must be bool")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")

        # Decay traces
        self.r1 *= math.exp(-dt / self.tau_plus)
        self.r2 *= math.exp(-dt / self.tau_x)
        self.o1 *= math.exp(-dt / self.tau_minus)
        self.o2 *= math.exp(-dt / self.tau_y)

        # Weight updates on spikes
        if post_spike:
            # LTP: pair + triplet pre-post-post
            self.weight += self.r1 * (self.a2_plus + self.a3_plus * self.o2)
        if pre_spike:
            # LTD: pair + triplet pre-pre-post
            self.weight -= self.o1 * (self.a2_minus + self.a3_minus * self.r2)

        # Clamp
        self.weight = max(self.w_min, min(self.w_max, self.weight))

        # Update traces after weight change (order matters — Pfister 2006 Eq. 3-4)
        if pre_spike:
            self.r1 += 1.0
            self.r2 += 1.0
        if post_spike:
            self.o1 += 1.0
            self.o2 += 1.0

        return self.weight

    def reset(self) -> None:
        """Forget the earlier spikes; keep the weight."""
        self.r1 = self.r2 = self.o1 = self.o2 = 0.0
