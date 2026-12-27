# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tripartite synapse: pre-neuron ↔ astrocyte ↔ post-neuron

"""Tripartite synapse with astrocyte-mediated neuromodulation.

The tripartite synapse (Araque et al. 1999, Perea et al. 2009) extends
classical pre-post synaptic transmission with bidirectional astrocyte
coupling:

1. Pre-synaptic spikes release glutamate → drives astrocyte IP3 production
2. Astrocyte Ca²⁺ oscillations → gliotransmitter release (D-serine/ATP)
3. Gliotransmitter modulates synaptic efficacy (facilitation or depression)

    from sc_neurocore.synapses.tripartite import TripartiteSynapse

    syn = TripartiteSynapse()
    for t in range(10000):
        syn.step(pre_spike=True, post_spike=False, dt=0.01)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..neurons.models.astrocyte import AstrocyteModel


@dataclass
class TripartiteSynapse:
    """Synapse with bidirectional astrocyte coupling.

    Attributes
    ----------
    base_weight : float, default=0.5
        Weight of the synapse without gliotransmitter, and its first weight.
    glut_per_spike : float, default=2.0
        Glutamate signal that a presynaptic spike adds; it drives the IP3 production (µM/s) and
        decays with 0.2 s.
    ca_threshold : float, default=0.3
        Astrocyte Ca²⁺ above which gliotransmitter is released (µM).
    facilitation : float, default=1.5
        Rate at which the weight rises for each µM of Ca²⁺ above the threshold (1/(µM s)).
    depression_rate : float, default=0.001
        Rate at which the weight returns to ``base_weight`` below the threshold (1/s).
    w_min : float, default=0.0
        Smallest weight.
    w_max : float, default=1.0
        Largest weight.
    """

    base_weight: float = 0.5
    glut_per_spike: float = 2.0
    ca_threshold: float = 0.3
    facilitation: float = 1.5
    depression_rate: float = 0.001
    w_min: float = 0.0
    w_max: float = 1.0

    def __post_init__(self) -> None:
        """Check the parameters and start at the baseline with a resting astrocyte."""
        if not math.isfinite(self.w_min) or not math.isfinite(self.w_max):
            raise ValueError("w_min and w_max must be finite")
        if self.w_min > self.w_max:
            raise ValueError("w_min must be <= w_max")
        if not math.isfinite(self.base_weight) or not (
            self.w_min <= self.base_weight <= self.w_max
        ):
            raise ValueError("base_weight must be finite and within [w_min, w_max]")
        if not math.isfinite(self.glut_per_spike) or self.glut_per_spike < 0.0:
            raise ValueError("glut_per_spike must be finite and non-negative")
        if not math.isfinite(self.ca_threshold) or self.ca_threshold < 0.0:
            raise ValueError("ca_threshold must be finite and non-negative")
        if not math.isfinite(self.facilitation) or self.facilitation < 0.0:
            raise ValueError("facilitation must be finite and non-negative")
        if not math.isfinite(self.depression_rate) or self.depression_rate < 0.0:
            raise ValueError("depression_rate must be finite and non-negative")

        self.weight = self.base_weight
        self.astrocyte = AstrocyteModel()
        self._glut_current = 0.0  # accumulated glutamate signal

    def step(self, pre_spike: bool, post_spike: bool, dt: float = 0.01) -> float:
        """Advance one time step.

        Parameters
        ----------
        pre_spike : bool
            Whether the presynaptic neuron spikes.
        post_spike : bool
            Whether the postsynaptic neuron spikes; the rule does not depend on it.
        dt : float, default=0.01
            Time step (s).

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
        if type(pre_spike) is not bool:
            raise TypeError("pre_spike must be a bool")
        if type(post_spike) is not bool:
            raise TypeError("post_spike must be a bool")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")

        # Pre-synaptic activity → glutamate → IP3
        if pre_spike:
            self._glut_current += self.glut_per_spike
        # Glutamate decays (tau_glut ~ 0.2s)
        self._glut_current *= math.exp(-dt / 0.2)

        # Step the astrocyte with glutamate-driven IP3 production
        self.astrocyte.dt = dt
        ca = self.astrocyte.step(self._glut_current)

        # Astrocyte modulation of synaptic weight
        if ca > self.ca_threshold:
            # Gliotransmitter release → synaptic facilitation
            self.weight += self.facilitation * (ca - self.ca_threshold) * dt
        else:
            # Slow return to the baseline without astrocyte support
            self.weight += (self.base_weight - self.weight) * self.depression_rate * dt

        self.weight = max(self.w_min, min(self.w_max, self.weight))
        return self.weight

    @property
    def ca(self) -> float:
        """Return the astrocyte's Ca²⁺ concentration (µM)."""
        return self.astrocyte.ca

    @property
    def ip3(self) -> float:
        """Return the astrocyte's IP3 concentration (µM)."""
        return self.astrocyte.ip3

    def effective_weight(self) -> float:
        """Return the present weight."""
        return self.weight

    def reset(self) -> None:
        """Return the weight to its baseline and the astrocyte to rest."""
        self.weight = self.base_weight
        self.astrocyte.reset()
        self._glut_current = 0.0
