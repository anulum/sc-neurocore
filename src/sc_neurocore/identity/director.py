# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Director that watches and corrects the identity substrate

"""Watch the activity of an identity substrate and change its weights when it leaves the bounds.

This is layer 16 of the SCPN framework for the substrate: it measures, names what is out of bounds
and makes one small correction for each finding.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_neurocore.spike_train_statistics import permutation_entropy

from ._dynamics import neuron_dynamics
from .substrate import IdentitySubstrate

RATE_BOUNDS = (5.0, 20.0)
"""Firing rate of a cortical neuron in hertz."""
CV_BOUNDS = (0.5, 1.5)
"""Coefficient of variation of the intervals; 1 for a Poisson process."""
FANO_BOUNDS = (0.5, 2.0)
"""Fano factor of the spike counts in 50 ms; 1 for a Poisson process."""
DENSITY_BOUNDS = (0.05, 0.95)
"""Least share of the built connections and largest share of all pairs that carry a weight."""
PRUNE_THRESHOLD = 0.01
"""Weights below this are set to zero when the connectivity is too dense."""
GROW_FRACTION = 0.02
"""Share of the zero weights that get a new value when the connectivity is too sparse."""


class DirectorController:
    """Watches the cortical neurons of a substrate and corrects its weights.

    The bounds stand in ``target_rate`` in hertz, ``target_cv`` and ``target_fano`` as pairs of a
    lowest and a highest value, and can be changed there.

    Parameters
    ----------
    substrate : IdentitySubstrate
        Network to watch. Its seed also seeds the random numbers of the corrections, so equal
        networks get equal corrections.
    """

    def __init__(self, substrate: IdentitySubstrate) -> None:
        self.substrate = substrate
        self.target_rate = RATE_BOUNDS
        self.target_cv = CV_BOUNDS
        self.target_fano = FANO_BOUNDS
        self._corrections_applied = 0
        self._rng = np.random.default_rng(substrate.seed)

    def monitor(self) -> dict[str, Any]:
        """Measure the last 500 steps.

        Returns
        -------
        dict[str, Any]
            ``mean_rate`` in hertz, ``cv`` and ``fano`` are means over the single cortical neurons;
            ``perm_entropy`` is the permutation entropy of the number of cortical spikes in each
            step, from 0 to 1; ``n_steps`` is the length of the history. With fewer than 50 steps
            the rate is 0 and the others are NaN.
        """
        history = self.substrate.spike_history
        if len(history) < 50:
            return {
                "mean_rate": 0.0,
                "cv": float("nan"),
                "fano": float("nan"),
                "perm_entropy": float("nan"),
                "n_steps": len(history),
            }

        recent = np.array(history[-500:], dtype=np.int8)
        return {
            **neuron_dynamics(recent, self.substrate.dt),
            "perm_entropy": permutation_entropy(recent.sum(axis=1, dtype=np.int64)),
            "n_steps": len(history),
        }

    def diagnose(self) -> list[str]:
        """Name what lies out of bounds.

        Returns
        -------
        list[str]
            Any of ``rate_too_high``, ``rate_too_low`` and ``silent``; ``too_regular`` and
            ``too_chaotic`` for the intervals; ``bursty`` for the spike counts;
            ``connectivity_too_dense`` when nearly every pair of cortical neurons is connected and
            ``connectivity_too_sparse`` when nearly all connections that were built have lost their
            weight.
        """
        metrics = self.monitor()
        return [
            *self._rate_problems(metrics["mean_rate"], metrics["n_steps"]),
            *(["too_regular"] if metrics["cv"] < self.target_cv[0] else []),
            *(["too_chaotic"] if metrics["cv"] > self.target_cv[1] else []),
            *(["bursty"] if metrics["fano"] > self.target_fano[1] else []),
            *self._connectivity_problems(),
        ]

    def _rate_problems(self, rate: float, steps: int) -> list[str]:
        """Compare the firing rate with its bounds."""
        if rate > self.target_rate[1]:
            return ["rate_too_high"]
        if 0 < rate < self.target_rate[0]:
            return ["rate_too_low"]
        return ["silent"] if rate == 0 and steps > 100 else []

    def _connectivity_problems(self) -> list[str]:
        """Count the cortical connections with a weight."""
        built = self.substrate.proj_ee.data.size
        carrying = np.count_nonzero(self.substrate.proj_ee.data)
        pairs = self.substrate.n_cortical * (self.substrate.n_cortical - 1)
        if carrying > DENSITY_BOUNDS[1] * pairs:
            return ["connectivity_too_dense"]
        return ["connectivity_too_sparse"] if carrying < DENSITY_BOUNDS[0] * built else []

    def correct(self) -> None:
        """Make one small change of the weights for each finding of :meth:`diagnose`.

        A silent network and one that fires too little get weaker inhibition. A network without
        input stays silent all the same, and its inhibition falls by a tenth in each call: correct
        only a network that is being driven.
        """
        problems = self.diagnose()
        if not problems:
            return

        substrate = self.substrate
        excitatory = substrate.proj_ee.data
        for problem in problems:
            if problem == "rate_too_high":
                substrate.proj_ie.data *= 1.1
            elif problem in ("rate_too_low", "silent"):
                substrate.proj_ie.data *= 0.9
            elif problem == "too_regular":
                _add_weight_noise(excitatory, 0.05, self._rng)
            elif problem == "too_chaotic":
                _pull_together(excitatory, factor=0.95)
            elif problem == "bursty":
                substrate.proj_ie.data *= 1.05
                substrate.proj_ii.data *= 1.05
            elif problem == "connectivity_too_dense":
                excitatory[excitatory < PRUNE_THRESHOLD] = 0.0
            else:
                _grow_synapses(excitatory, GROW_FRACTION, self._rng)

        self._corrections_applied += 1

    def report(self) -> str:
        """Write the measurements, their bounds and the diagnosis as text.

        Returns
        -------
        str
            One line for each measurement, the number of corrections and the diagnosis.
        """
        metrics = self.monitor()
        problems = self.diagnose()

        lines = [
            f"Rate: {metrics['mean_rate']:.1f} Hz (target: {self.target_rate[0]}-{self.target_rate[1]})",
            f"CV: {metrics['cv']:.2f} (target: {self.target_cv[0]}-{self.target_cv[1]})",
            f"Fano: {metrics['fano']:.2f} (target: {self.target_fano[0]}-{self.target_fano[1]})",
            f"Permutation entropy: {metrics['perm_entropy']:.3f}",
            f"Corrections applied: {self._corrections_applied}",
        ]

        if problems:
            lines.append(f"Diagnosis: {', '.join(problems)}")
        else:
            lines.append("Diagnosis: healthy")

        return "\n".join(lines)


def _add_weight_noise(data: np.ndarray[Any, Any], scale: float, rng: np.random.Generator) -> None:
    """Add Gaussian noise to the weights above zero and keep them at zero or above."""
    mask = data > 0
    data[mask] = np.maximum(data[mask] + rng.normal(0, scale, size=int(mask.sum())), 0.0)


def _pull_together(data: np.ndarray[Any, Any], factor: float) -> None:
    """Shrink the distance of the weights above zero from their mean; zeros stay zero."""
    mask = data > 0
    if mask.any():
        mean = float(data[mask].mean())
        data[mask] = mean + factor * (data[mask] - mean)


def _grow_synapses(data: np.ndarray[Any, Any], fraction: float, rng: np.random.Generator) -> None:
    """Give a share of the zero weights, one at least, a small positive value."""
    zeros = np.flatnonzero(data == 0.0)
    chosen = rng.choice(zeros, size=max(1, int(zeros.size * fraction)), replace=False)
    data[chosen] = rng.uniform(0.01, 0.1, size=chosen.size)
