# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantum-Inspired Ising Machine Solver

"""Quantum-inspired Ising machine solver with stochastic Metropolis annealing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class StochasticIsingGraph:
    """Search a low-energy spin configuration by simulated annealing.

    The energy of the spins S_i in {-1, 1} is
    ``E = -sum_(i<j) J_ij S_i S_j - sum_i h_i S_i``.

    Attributes
    ----------
    num_spins : int
        Number of spins.
    J : np.ndarray[Any, Any]
        Symmetric coupling matrix with a zero diagonal. A positive entry favours equal
        spins.
    h : np.ndarray[Any, Any] | None, default=None
        Bias of every spin, zero if left out.
    temperature : float, default=1.0
        Temperature of the next step, in the unit of the energy.
    anneal_rate : float, default=0.99
        Factor applied to the temperature after every step, above 0 and at most 1.
    seed : int | None, default=None
        Seed of the start and of every step. Without it the seed is drawn from the
        global generator of NumPy, so ``np.random.seed`` still fixes a run.
    """

    num_spins: int
    J: np.ndarray[Any, Any]
    h: np.ndarray[Any, Any] | None = None
    temperature: float = 1.0
    anneal_rate: float = 0.99
    seed: int | None = None

    def __post_init__(self) -> None:
        """Check the problem and draw the spins of the start."""
        self.J = np.asarray(self.J, dtype=np.float64)
        bias = self._bias()
        if self.J.shape != (self.num_spins, self.num_spins):
            raise ValueError(f"J must have shape ({self.num_spins}, {self.num_spins})")
        if bias.shape != (self.num_spins,):
            raise ValueError(f"h must have shape ({self.num_spins},)")
        if not (np.isfinite(self.J).all() and np.isfinite(bias).all()):
            raise ValueError("J and h must hold finite values only")
        rounding = 1e-9 * np.abs(self.J).max(initial=0.0)
        if (np.abs(self.J - self.J.T) > rounding).any() or np.diagonal(self.J).any():
            raise ValueError("J must be symmetric with a zero diagonal")
        self.J = 0.5 * (self.J + self.J.T)
        if not (math.isfinite(self.temperature) and self.temperature > 0.0):
            raise ValueError("temperature must be finite and above zero")
        if not 0.0 < self.anneal_rate <= 1.0:
            raise ValueError("anneal_rate must be above 0 and at most 1")
        seed = int(np.random.randint(2**31)) if self.seed is None else self.seed
        self._rng = np.random.default_rng(seed)
        self.spins: NDArray[np.int8] = self._rng.integers(0, 2, self.num_spins, dtype=np.int8)
        self.bipolar_spins: NDArray[np.int8] = 2 * self.spins - 1

    def _bias(self) -> NDArray[np.float64]:
        if self.h is None:
            return np.zeros(self.num_spins, dtype=np.float64)
        return np.asarray(self.h, dtype=np.float64)

    def _flip_probability(self, increase: float) -> float:
        """Return the probability of the flipped spin when all others stay."""
        if increase == 0.0:
            return 0.5
        if self.temperature == 0.0:
            return 1.0 if increase < 0.0 else 0.0
        ratio = abs(increase) / self.temperature
        kept = math.exp(-ratio) / (1.0 + math.exp(-ratio))
        return kept if increase > 0.0 else 1.0 - kept

    def step(self) -> float:
        """Draw every spin anew from its distribution, given the others, and cool down.

        The spins take their turn in a random order, and each one sees the changes before
        it. All spins at once would not do: in a chain with alternating spins every
        single flip lowers the energy, but all flips together give the alternating
        chain again, and the search would never leave the highest energy. A flip that
        leaves the energy as it is has the probability one half; were it certain, all
        spins without coupling would flip together in every step.

        Returns
        -------
        float
            Energy after the step.
        """
        field = self.J @ self.bipolar_spins + self._bias()
        draws = self._rng.random(self.num_spins)
        for spin in self._rng.permutation(self.num_spins):
            value = int(self.bipolar_spins[spin])
            if draws[spin] < self._flip_probability(2.0 * value * float(field[spin])):
                self.bipolar_spins[spin] = -value
                field -= 2.0 * value * self.J[spin]
        self.spins = (self.bipolar_spins + 1) // 2
        self.temperature *= self.anneal_rate
        return self.get_energy()

    def solve(self, n_steps: int) -> NDArray[np.int8]:
        """Run the annealing and keep the best configuration of the start and of every step.

        Parameters
        ----------
        n_steps : int
            Steps to run, each with one turn for every spin. It may be zero.

        Returns
        -------
        NDArray[np.int8]
            The configuration of lowest energy as zeros and ones. The graph holds it
            afterwards.

        Raises
        ------
        ValueError
            If ``n_steps`` is negative.
        """
        if n_steps < 0:
            raise ValueError(f"n_steps must be >= 0, got {n_steps}")
        best, lowest = self.bipolar_spins.copy(), self.get_energy()
        for _ in range(n_steps):
            energy = self.step()
            if energy < lowest:
                best, lowest = self.bipolar_spins.copy(), energy
        self.bipolar_spins = best
        self.spins = (best + 1) // 2
        return self.spins.copy()

    def get_energy(self) -> float:
        """Return the energy of the present configuration.

        Returns
        -------
        float
            Energy in the unit of ``J`` and ``h``.
        """
        # Every pair stands twice in the symmetric matrix.
        pairs = 0.5 * self.bipolar_spins @ self.J @ self.bipolar_spins
        return float(-pairs - self._bias() @ self.bipolar_spins)

    def get_config(self) -> NDArray[np.int8]:
        """Return the present configuration.

        Returns
        -------
        NDArray[np.int8]
            Spins as zeros and ones.
        """
        return self.spins
