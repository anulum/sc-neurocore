# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Dopamine-Gated STDP Synapse (Izhikevich 2007)

"""Dopamine-gated STDP: learning rate modulated by global reward signal.

Standard STDP with an eligibility trace gated by dopamine concentration.
Weight updates only occur when dopamine is present, solving the distal
reward problem:

    dw/dt  = lr * DA(t) * e(t)
    de/dt  = -e/tau_e + STDP(delta_t) * delta(t_spike)
    dDA/dt = -DA/tau_DA + reward(t)

On a pre-spike: eligibility += a_minus * trace_post (LTD contribution).
On a post-spike: eligibility += a_plus * trace_pre (LTP contribution).

The dopamine signal integrates reward over tau_DA, providing a slow
modulatory signal that gates Hebbian plasticity.

Reference: Izhikevich (2007) "Solving the distal reward problem through
linkage of STDP and dopamine signaling", Cerebral Cortex 17(10).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class DopamineStdpSynapse:
    """Dopamine-gated STDP synapse (Izhikevich 2007).

    Attributes
    ----------
    weight : float, default=0.5
        Synaptic weight.
    w_min : float, default=0.0
        Minimum weight.
    w_max : float, default=1.0
        Maximum weight.
    tau_e : float, default=1000.0
        Time constant of the eligibility trace (ms).
    tau_da : float, default=200.0
        Decay time constant of the dopamine (ms).
    tau_pre : float, default=20.0
        Time constant of the presynaptic trace (ms).
    tau_post : float, default=20.0
        Time constant of the postsynaptic trace (ms).
    a_plus : float, default=1.0
        Amplitude of potentiation.
    a_minus : float, default=-1.0
        Amplitude of depression; zero or negative.
    lr : float, default=0.001
        Learning rate.
    dt : float, default=1.0
        Time step (ms), over which the reward is constant.
    eligibility : float, default=0.0
        Eligibility trace.
    dopamine : float, default=0.0
        Dopamine level.
    trace_pre : float, default=0.0
        Presynaptic trace; a presynaptic spike adds 1.
    trace_post : float, default=0.0
        Postsynaptic trace; a postsynaptic spike adds 1.
    """

    weight: float = 0.5
    w_min: float = 0.0
    w_max: float = 1.0
    tau_e: float = 1000.0
    tau_da: float = 200.0
    tau_pre: float = 20.0
    tau_post: float = 20.0
    a_plus: float = 1.0
    a_minus: float = -1.0
    lr: float = 0.001
    dt: float = 1.0

    eligibility: float = 0.0
    dopamine: float = 0.0
    trace_pre: float = 0.0
    trace_post: float = 0.0

    def __post_init__(self) -> None:
        """Check the state and the parameters."""
        for name in ("tau_e", "tau_da", "tau_pre", "tau_post", "dt"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        for name in (
            "weight",
            "w_min",
            "w_max",
            "a_plus",
            "a_minus",
            "lr",
            "eligibility",
            "dopamine",
            "trace_pre",
            "trace_post",
        ):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")

        if self.w_min > self.w_max:
            raise ValueError("w_min must be less than or equal to w_max")
        if not (self.w_min <= self.weight <= self.w_max):
            raise ValueError("weight must be within [w_min, w_max]")
        if self.a_plus < 0.0:
            raise ValueError("a_plus must be non-negative")
        if self.a_minus > 0.0:
            raise ValueError("a_minus must be non-positive")
        if self.lr < 0.0:
            raise ValueError("lr must be non-negative")
        for name in ("dopamine", "trace_pre", "trace_post"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")

    def step(self, pre_spike: bool, post_spike: bool, reward: float) -> float:
        """Advance one timestep with spike indicators and reward signal.

        The traces, the eligibility and the dopamine follow the exact solution of their
        equations. The weight then moves by ``lr * dopamine * eligibility * dt``, with the
        values at the end of the step, and stays within its bounds.

        Parameters
        ----------
        pre_spike : bool
            Whether the presynaptic neuron spikes at the end of the step.
        post_spike : bool
            Whether the postsynaptic neuron spikes at the end of the step.
        reward : float
            Reward per millisecond during the step.

        Returns
        -------
        float
            The weight after the step.

        Raises
        ------
        TypeError
            If a spike is not a ``bool``.
        ValueError
            If the reward is not finite.
        """
        if type(pre_spike) is not bool or type(post_spike) is not bool:
            raise TypeError("pre_spike and post_spike must be bool")
        if not math.isfinite(reward):
            raise ValueError("reward must be finite")

        # Decay traces.
        self.trace_pre *= math.exp(-self.dt / self.tau_pre)
        self.trace_post *= math.exp(-self.dt / self.tau_post)
        self.eligibility *= math.exp(-self.dt / self.tau_e)
        # Exact for a reward that is constant during the step.
        kept = math.exp(-self.dt / self.tau_da)
        self.dopamine = self.dopamine * kept + reward * self.tau_da * (1.0 - kept)

        if pre_spike:
            # LTD from accumulated post-trace.
            self.eligibility += self.a_minus * self.trace_post
            self.trace_pre += 1.0

        if post_spike:
            # LTP from accumulated pre-trace.
            self.eligibility += self.a_plus * self.trace_pre
            self.trace_post += 1.0

        # Dopamine-gated weight update.
        dw = self.lr * self.dopamine * self.eligibility * self.dt
        self.weight = max(self.w_min, min(self.w_max, self.weight + dw))
        return self.weight

    def reset(self) -> None:
        """Reset state to initial conditions."""
        self.eligibility = 0.0
        self.dopamine = 0.0
        self.trace_pre = 0.0
        self.trace_post = 0.0
