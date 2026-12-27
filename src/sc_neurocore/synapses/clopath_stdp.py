# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Voltage-based STDP (Clopath et al. 2010)

"""Voltage-based STDP that unifies rate and spike-timing plasticity.

Clopath, Büsing, Vasilaki & Gerstner, Nature Neurosci. 13(3):344-352, 2010.

The weight falls with each presynaptic spike and rises while the postsynaptic
neuron is depolarised:

    dw/dt = -A_LTD * X(t) * [u_minus - theta_minus]
            + A_LTP * x_bar * [u - theta_plus] * [u_plus - theta_minus]

``[z]`` is ``z`` where it is positive, else 0. ``X`` is the presynaptic spike
train, a unit impulse per spike, and ``x_bar`` its average over ``tau_x``, so one
spike raises ``x_bar`` by ``1 / tau_x``. ``u_minus`` and ``u_plus`` are averages
of the postsynaptic voltage ``u``. ``A_LTD`` is constant here; the paper also
gives a form in which it follows the mean depolarisation.

    from sc_neurocore.synapses.clopath_stdp import ClopathSTDP
    syn = ClopathSTDP()
    for t in range(1000):
        syn.step(pre_spike=..., u_post=..., dt=0.1)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class ClopathSTDP:
    """Voltage-based STDP (Clopath et al. 2010).

    The defaults are the paper's values for the visual cortex.

    Attributes
    ----------
    a_ltd : float, default=14e-5
        Amplitude of the depression (1/mV).
    a_ltp : float, default=8e-5
        Amplitude of the potentiation (1/mV²).
    tau_x : float, default=15.0
        Time constant of the presynaptic average (ms).
    tau_minus : float, default=10.0
        Time constant of the voltage average of the depression (ms).
    tau_plus : float, default=7.0
        Time constant of the voltage average of the potentiation (ms).
    theta_minus : float, default=-70.6
        Voltage above which both averages count (mV).
    theta_plus : float, default=-45.3
        Voltage above which the momentary voltage potentiates (mV).
    w_min : float, default=0.0
        Smallest weight.
    w_max : float, default=1.0
        Largest weight.
    weight : float, default=0.5
        Weight of the synapse.
    u_rest : float, default=-70.6
        Resting voltage of the postsynaptic neuron, at which both averages start (mV).
    x_bar : float, default=field(init=False)
        Presynaptic average (1/ms).
    u_bar_minus : float, default=field(init=False)
        Voltage average of the depression (mV).
    u_bar_plus : float, default=field(init=False)
        Voltage average of the potentiation (mV).
    """

    a_ltd: float = 14e-5
    a_ltp: float = 8e-5
    tau_x: float = 15.0
    tau_minus: float = 10.0
    tau_plus: float = 7.0
    theta_minus: float = -70.6
    theta_plus: float = -45.3
    w_min: float = 0.0
    w_max: float = 1.0
    weight: float = 0.5
    u_rest: float = -70.6
    x_bar: float = field(init=False)
    u_bar_minus: float = field(init=False)
    u_bar_plus: float = field(init=False)

    def __post_init__(self) -> None:
        """Check the parameters and put the averages at rest."""
        for name in ("a_ltd", "a_ltp"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("tau_x", "tau_minus", "tau_plus"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("theta_minus", "theta_plus", "w_min", "w_max", "weight", "u_rest"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.theta_plus <= self.theta_minus:
            raise ValueError("theta_plus must be greater than theta_minus")
        if self.w_min > self.w_max:
            raise ValueError("w_min must be less than or equal to w_max")
        if not (self.w_min <= self.weight <= self.w_max):
            raise ValueError("weight must be within [w_min, w_max]")

        self.reset()

    def step(self, pre_spike: bool, u_post: float, dt: float = 1.0) -> float:
        """Advance one time step in which the voltage is constant.

        Parameters
        ----------
        pre_spike : bool
            Whether the presynaptic neuron spikes in this step.
        u_post : float
            Postsynaptic membrane voltage (mV).
        dt : float, default=1.0
            Time step (ms).

        Returns
        -------
        float
            Updated weight.

        Raises
        ------
        TypeError
            If ``pre_spike`` is not a ``bool``.
        ValueError
            If the voltage is not finite or the time step not finite and positive.
        """
        if type(pre_spike) is not bool:
            raise TypeError("pre_spike must be bool")
        if not math.isfinite(u_post):
            raise ValueError("u_post must be finite")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")

        if pre_spike:
            self.weight -= self.a_ltd * max(0.0, self.u_bar_minus - self.theta_minus)

        decay_x = math.exp(-dt / self.tau_x)
        # The integral of the decaying presynaptic average over the step.
        pre = self.x_bar * self.tau_x * (1.0 - decay_x)
        depolarised = max(0.0, u_post - self.theta_plus)
        self.weight += self.a_ltp * pre * depolarised * max(0.0, self.u_bar_plus - self.theta_minus)
        self.weight = max(self.w_min, min(self.w_max, self.weight))

        self.x_bar *= decay_x
        if pre_spike:
            self.x_bar += 1.0 / self.tau_x
        self.u_bar_minus += (u_post - self.u_bar_minus) * (1.0 - math.exp(-dt / self.tau_minus))
        self.u_bar_plus += (u_post - self.u_bar_plus) * (1.0 - math.exp(-dt / self.tau_plus))
        return self.weight

    def reset(self) -> None:
        """Forget the presynaptic spikes and put both voltage averages at rest; keep the weight."""
        self.x_bar = 0.0
        self.u_bar_minus = self.u_rest
        self.u_bar_plus = self.u_rest
