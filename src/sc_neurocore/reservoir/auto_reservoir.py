# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spiking reservoir near its critical weight

"""A spiking reservoir (liquid state machine) whose recurrent weights sit near a critical value.

Freddi, Cicala, Marzetti & Basti 2025 (doi:10.1038/s41598-025-18004-y) derive a critical mean weight
from a mean-field equation. Without a refractory period it is the threshold over the number of
connections that a neuron receives. A neuron of this module adds ``leak`` times its input to the
membrane, so its value is ``threshold / (leak * n_neurons * connectivity)``. When the membranes are
spread evenly below the threshold, a spike then causes one more on average. Above this weight most
neurons fire at every step as soon as the input makes some of them fire.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

#: Standard deviation of the recurrent weights as a share of the critical weight.
SPREAD = 0.5

#: Steps of a run at which `AutoCriticalReservoir.metrics` measures the branching ratio.
BRANCHING_STEPS = 100


@dataclass
class ReservoirMetrics:
    """What a run says about a reservoir.

    Attributes
    ----------
    firing_fraction : float
        Share of the neurons that fire in a step, averaged over the run.
    criticality_error : float
        Distance of `branching_ratio` from 1.
    kernel_quality : float
        Rank of the states over the number of steps. It cannot exceed neurons over steps.
    spectral_radius : float
        Largest absolute eigenvalue of the recurrent weights.
    branching_ratio : float
        Neurons whose next spike appears or vanishes when the spike of one neuron does, averaged
        over the neurons and over up to 100 steps of the run.
    """

    firing_fraction: float
    criticality_error: float
    kernel_quality: float
    spectral_radius: float
    branching_ratio: float

    def summary(self) -> str:
        """Return the five numbers in one line of text."""
        return (
            f"Reservoir: firing={self.firing_fraction:.3f}, "
            f"branching={self.branching_ratio:.2f}, "
            f"criticality_err={self.criticality_error:.2f}, "
            f"kernel_q={self.kernel_quality:.3f}, "
            f"spectral_r={self.spectral_radius:.3f}"
        )


class AutoCriticalReservoir:
    """Spiking reservoir with recurrent weights near the critical value and a linear readout.

    The weights are normally distributed with the mean ``relative_weight * w_critical`` and half
    of ``w_critical`` as standard deviation. The input decides whether the network is active at
    all, because a neuron fires only when its input exceeds the threshold. Call `metrics` with your
    input to see how near to the critical state it comes.

    Parameters
    ----------
    n_inputs : int
        Number of input channels.
    n_neurons : int, default=1000
        Size of the reservoir.
    n_outputs : int, default=10
        Number of values that the readout gives.
    threshold : float, default=1.0
        Membrane value from which a neuron fires; it is taken off the membrane at a spike.
    leak : float, default=0.1
        Share of the membrane that is replaced by the input in a step, above 0 and at most 1.
    connectivity : float, default=0.1
        Probability of a connection from one neuron to another, above 0 and at most 1.
    seed : int, default=42
        Seed of all weights.
    relative_weight : float, default=0.9
        Mean recurrent weight as a share of the critical one. 0 gives weights around zero, which
        is the network of the versions up to 4.3.0.

    Raises
    ------
    ValueError
        If a size is below 1, `threshold` is not a finite number above 0, `leak` or `connectivity`
        lies outside its range, or `relative_weight` is negative or not finite.
    """

    def __init__(
        self,
        n_inputs: int,
        n_neurons: int = 1000,
        n_outputs: int = 10,
        threshold: float = 1.0,
        leak: float = 0.1,
        connectivity: float = 0.1,
        seed: int = 42,
        relative_weight: float = 0.9,
    ) -> None:
        sizes = {"n_inputs": n_inputs, "n_neurons": n_neurons, "n_outputs": n_outputs}
        for name, size in sizes.items():
            if size < 1:
                raise ValueError(f"{name} must be at least 1, got {size}")
        if not 0.0 < threshold < np.inf:
            raise ValueError(f"threshold must be a finite number above 0, got {threshold}")
        for name, share in {"leak": leak, "connectivity": connectivity}.items():
            if not 0.0 < share <= 1.0:
                raise ValueError(f"{name} must be above 0 and at most 1, got {share}")
        if not 0.0 <= relative_weight < np.inf:
            raise ValueError(
                f"relative_weight must be a finite number from 0, got {relative_weight}"
            )
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.n_outputs = n_outputs
        self.threshold = threshold
        self.leak = leak
        self.connectivity = connectivity
        self.relative_weight = relative_weight
        self.w_critical = threshold / (leak * (n_neurons * connectivity))

        rng = np.random.RandomState(seed)
        mask = rng.random((n_neurons, n_neurons)) < connectivity
        np.fill_diagonal(mask, False)
        relative = relative_weight + SPREAD * rng.randn(n_neurons, n_neurons)
        self.W_res = relative * self.w_critical * mask
        self.W_in = rng.randn(n_neurons, n_inputs) * np.sqrt(2.0 / n_inputs)
        self.W_out = np.zeros((n_outputs, n_neurons))
        self.reset()

    @property
    def spectral_radius(self) -> float:
        """Largest absolute eigenvalue of the recurrent weights, computed at every access."""
        return float(np.abs(np.linalg.eigvals(self.W_res)).max())

    def reset(self) -> None:
        """Clear the membranes and the spikes; all weights stay."""
        self._v = np.zeros(self.n_neurons)
        self._spikes = np.zeros(self.n_neurons)

    def _membranes(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return the membranes at the next step before any neuron fires."""
        values = np.asarray(x, dtype=np.float64)
        if values.shape != (self.n_inputs,) or not np.isfinite(values).all():
            raise ValueError(f"a step takes {self.n_inputs} finite inputs, got {x!r}")
        current = self.W_in @ values + self.W_res @ self._spikes
        return np.asarray((1.0 - self.leak) * self._v + self.leak * current)

    def step(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Advance the network by one step.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            One value for each input channel.

        Returns
        -------
        np.ndarray[Any, Any]
            1 for each neuron that fires, 0 for the others.
        """
        self._v = self._membranes(x)
        self._spikes = (self._v >= self.threshold).astype(np.float64)
        self._v -= self._spikes * self.threshold
        return self._spikes.copy()

    def run(self, inputs: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Run the network from rest and return its spikes.

        Parameters
        ----------
        inputs : np.ndarray[Any, Any]
            Array of shape (steps, n_inputs).

        Returns
        -------
        np.ndarray[Any, Any]
            Spikes of shape (steps, n_neurons).
        """
        self.reset()
        states = np.zeros((len(inputs), self.n_neurons))
        for state, x in zip(states, inputs, strict=True):
            state[:] = self.step(x)
        return states

    def fit_readout(
        self, states: np.ndarray[Any, Any], targets: np.ndarray[Any, Any], ridge: float = 1e-4
    ) -> None:
        """Train the readout with ridge regression.

        Parameters
        ----------
        states : np.ndarray[Any, Any]
            Array of shape (steps, n_neurons).
        targets : np.ndarray[Any, Any]
            Array of shape (steps, n_outputs).
        ridge : float, default=1e-4
            Weight of the squared readout weights against the squared error.
        """
        reg = ridge * np.eye(self.n_neurons)
        self.W_out = np.linalg.solve(states.T @ states + reg, states.T @ targets).T

    def predict(self, states: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Apply the readout to states.

        Parameters
        ----------
        states : np.ndarray[Any, Any]
            Array of shape (steps, n_neurons).

        Returns
        -------
        np.ndarray[Any, Any]
            Predictions of shape (steps, n_outputs).
        """
        return np.asarray(states @ self.W_out.T)

    def train_and_predict(
        self,
        train_inputs: np.ndarray[Any, Any],
        train_targets: np.ndarray[Any, Any],
        test_inputs: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, Any]:
        """Train the readout on one run and predict from a second one, both from rest.

        Parameters
        ----------
        train_inputs : np.ndarray[Any, Any]
            Array of shape (steps, n_inputs).
        train_targets : np.ndarray[Any, Any]
            Array of shape (steps, n_outputs).
        test_inputs : np.ndarray[Any, Any]
            Array of shape (test steps, n_inputs).

        Returns
        -------
        np.ndarray[Any, Any]
            Predictions of shape (test steps, n_outputs).
        """
        self.fit_readout(self.run(train_inputs), train_targets)
        return self.predict(self.run(test_inputs))

    def _changed_by_one_spike(self, x: np.ndarray[Any, Any]) -> float:
        """Return how many next spikes change on average when that of one neuron is flipped."""
        membranes = self._membranes(x)[:, np.newaxis]
        flipped = membranes + self.leak * self.W_res * (1.0 - 2.0 * self._spikes)
        changed = (flipped >= self.threshold) != (membranes >= self.threshold)
        return float(changed.sum() / self.n_neurons)

    def metrics(self, inputs: np.ndarray[Any, Any]) -> ReservoirMetrics:
        """Run the network from rest and measure its activity.

        Parameters
        ----------
        inputs : np.ndarray[Any, Any]
            Array of shape (steps, n_inputs) with at least one step.

        Returns
        -------
        ReservoirMetrics
            Activity, branching ratio, rank of the states and spectral radius.

        Raises
        ------
        ValueError
            If there is no step.
        """
        steps = len(inputs)
        if steps == 0:
            raise ValueError("inputs must hold at least one step")
        measured = set(np.linspace(0, steps - 1, min(steps, BRANCHING_STEPS), dtype=int).tolist())
        self.reset()
        states = np.zeros((steps, self.n_neurons))
        changes = []
        for step, x in enumerate(inputs):
            if step in measured:
                changes.append(self._changed_by_one_spike(x))
            states[step] = self.step(x)
        branching = float(np.mean(changes))
        return ReservoirMetrics(
            firing_fraction=float(states.mean()),
            criticality_error=abs(branching - 1.0),
            kernel_quality=float(np.linalg.matrix_rank(states)) / steps,
            spectral_radius=self.spectral_radius,
            branching_ratio=branching,
        )
