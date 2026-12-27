# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Short-Term Plasticity Synapse (Tsodyks-Markram 1997)

"""Short-term plasticity (STP): facilitation and depression.

Tsodyks-Markram model of use-dependent synaptic dynamics on ms-to-s timescale.

Equations:

    dx/dt = (1 - x) / tau_d - u * x * delta(t_spike)
    du/dt = (U - u) / tau_f + U * (1 - u) * delta(t_spike)
    PSC = A * u * x * delta(t_spike)

x: available resources (depression variable, starts at 1.0).
u: release probability (facilitation variable, starts at U).

Depressing synapses (high U, slow recovery tau_d, fast tau_f) model cortical
pyramidal-pyramidal connections. Facilitating synapses (low U, fast recovery
tau_d, slow tau_f) model cortical pyramidal-interneuron connections.

Reference: Tsodyks & Markram (1997), Markram et al. (1998).
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class ShortTermPlasticitySynapse:
    """Short-term plasticity synapse (Tsodyks-Markram 1997).

    Attributes
    ----------
    x : float, default=1.0
        Available resources (depression).
    u : float, default=0.5
        Release probability (facilitation); start it at ``u_base`` for a synapse at rest.
    u_base : float, default=0.5
        Baseline release probability U.
    tau_d : float, default=200.0
        Time constant with which the resources recover (ms).
    tau_f : float, default=20.0
        Time constant with which the release probability returns to ``u_base`` (ms).
    amplitude : float, default=1.0
        Maximum amplitude of the postsynaptic current.
    dt : float, default=1.0
        Time step (ms). The recovery between spikes is exact for every step.
    """

    x: float = 1.0
    u: float = 0.5
    u_base: float = 0.5
    tau_d: float = 200.0
    tau_f: float = 20.0
    amplitude: float = 1.0
    dt: float = 1.0

    def __post_init__(self) -> None:
        """Check the state and the parameters."""
        for name in ("x", "u", "u_base"):
            value = getattr(self, name)
            if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if self.u_base == 0.0:
            raise ValueError("u_base must be positive")

        for name in ("tau_d", "tau_f", "dt"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        if not math.isfinite(self.amplitude) or self.amplitude < 0.0:
            raise ValueError("amplitude must be finite and non-negative")

    @classmethod
    def new_depressing(cls) -> ShortTermPlasticitySynapse:
        """Create a depressing synapse (cortical pyramidal to pyramidal)."""
        return cls(
            x=1.0,
            u=0.5,
            u_base=0.5,
            tau_d=200.0,
            tau_f=20.0,
            amplitude=1.0,
        )

    @classmethod
    def new_facilitating(cls) -> ShortTermPlasticitySynapse:
        """Create a facilitating synapse (cortical pyramidal to interneuron)."""
        return cls(
            x=1.0,
            u=0.1,
            u_base=0.1,
            tau_d=50.0,
            tau_f=500.0,
            amplitude=1.0,
        )

    def step(self, pre_spike: bool) -> float:
        """Advance one time step and return the postsynaptic current.

        Between spikes ``x`` recovers toward 1 and ``u`` returns toward ``u_base``. A presynaptic
        spike raises ``u``, gives the current ``amplitude * u * x`` and then lowers ``x``.

        Parameters
        ----------
        pre_spike : bool
            Whether the presynaptic neuron spikes at the end of the step.

        Returns
        -------
        float
            Postsynaptic current of the step; 0 without a spike.

        Raises
        ------
        TypeError
            If the spike is not a ``bool``.
        """
        if type(pre_spike) is not bool:
            raise TypeError("pre_spike must be bool")

        # Recover between spikes: the exact solution of both equations over one step.
        self.x = 1.0 - (1.0 - self.x) * math.exp(-self.dt / self.tau_d)
        self.u = self.u_base + (self.u - self.u_base) * math.exp(-self.dt / self.tau_f)

        if pre_spike:
            # Facilitation: increase release probability.
            self.u += self.u_base * (1.0 - self.u)
            # Compute PSC before depression.
            psc = self.amplitude * self.u * self.x
            # Depression: consume resources.
            self.x -= self.u * self.x
            self.x = max(self.x, 0.0)
            return psc
        return 0.0

    def reset(self) -> None:
        """Reset state to initial conditions."""
        self.x = 1.0
        self.u = self.u_base
