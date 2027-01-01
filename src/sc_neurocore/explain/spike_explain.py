# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike-level explainability methods

"""Three ways to ask which input spikes a network's output rests on.

- SpikeAttributor reads the weights only: every input spike gets the size of
  the weight paths that lead from it to one output neuron.
- TemporalSaliency runs the network once for every input spike, without it.
- CausalImportance runs the network once for every input neuron, silenced.

References
----------
E. Nguyen, M. Nauta, G. Englebienne and C. Seifert, "Feature Attribution
Explanations for Spiking Neural Networks", 2023,
https://arxiv.org/abs/2311.02110. Their method also uses the spikes of the
hidden layers; SpikeAttributor does not.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ExplanationResult:
    """Result of an explanation method."""

    method: str
    importance_map: np.ndarray[Any, Any]  # (T, N) importance scores
    top_spikes: list[tuple[int, int, float]] = field(default_factory=list)
    summary_text: str = ""

    def top_k(self, k: int = 10) -> list[tuple[int, int, float]]:
        """Return top-k most important (timestep, neuron_id, score) tuples."""
        flat = self.importance_map.ravel()
        indices = np.argsort(flat)[::-1][:k]
        T = self.importance_map.shape[0]
        results = []
        for idx in indices:
            t = idx // self.importance_map.shape[1]
            n = idx % self.importance_map.shape[1]
            results.append((int(t), int(n), float(flat[idx])))
        return results

    def summary(self) -> str:
        """Render a human-readable report of the top attributed inputs."""
        top = self.top_k(5)
        lines = [f"Explanation ({self.method}):"]
        for t, n, score in top:
            lines.append(f"  t={t}, neuron={n}: importance={score:.4f}")
        return "\n".join(lines)


def _check_chain(
    spikes: np.ndarray[Any, Any], weights: list[np.ndarray[Any, Any]], output_neuron: int
) -> None:
    """Refuse spikes, weights and an output neuron that do not form one network."""
    if spikes.ndim != 2:
        raise ValueError("spikes must have the shape (T, N_input)")
    if not weights or any(w.ndim != 2 for w in weights):
        raise ValueError("weights must be matrices of shape (n_out, n_in), at least one")
    n_in = spikes.shape[1]
    for layer, w in enumerate(weights):
        if w.shape[1] != n_in:
            raise ValueError(f"weights[{layer}] takes {w.shape[1]} inputs, but gets {n_in}")
        if not np.isfinite(w).all():
            raise ValueError(f"weights[{layer}] holds a value that is not finite")
        n_in = w.shape[0]
    if not 0 <= output_neuron < n_in:
        raise ValueError(f"output_neuron must be from 0 to {n_in - 1}")


class SpikeAttributor:
    """Attribution of one output neuron to the input spikes by weight paths.

    The score of a spike is the sum, over all paths through the layers, of the
    products of the absolute weights on the path, times a decay for the age of
    the spike. The network is not run: thresholds, membranes and the spikes of
    the hidden layers play no part, and inhibition counts like excitation.

    Parameters
    ----------
    decay : float, default=0.9
        Factor for every timestep between the spike and the last timestep.
    """

    def __init__(self, decay: float = 0.9):
        self.decay = decay

    def attribute(
        self,
        spikes: np.ndarray[Any, Any],
        weights: list[np.ndarray[Any, Any]],
        output_neuron: int = 0,
    ) -> ExplanationResult:
        """Compute per-input-spike attribution scores.

        Parameters
        ----------
        spikes : np.ndarray[Any, Any]
            Input spike trains of shape (T, N_input).
        weights : list[np.ndarray[Any, Any]]
            Weight matrices from the input to the output, each of shape
            (n_out, n_in).
        output_neuron : int, default=0
            Which output neuron to explain.

        Returns
        -------
        ExplanationResult
            Importance map of shape (T, N_input). Its largest score is one, or
            zero when no path carries a spike.

        Raises
        ------
        ValueError
            If a shape does not fit the next one, a weight is not finite, or
            there is no such output neuron.
        """
        _check_chain(spikes, weights, output_neuron)

        # One row vector goes back through the chain, so every path is counted once.
        paths = np.abs(weights[-1][output_neuron]).astype(np.float64)
        for w in reversed(weights[:-1]):
            paths = paths @ np.abs(w)
        ages = np.arange(spikes.shape[0] - 1, -1, -1)
        importance = spikes.astype(np.float64) * paths * (self.decay**ages)[:, np.newaxis]

        max_val = importance.max(initial=0.0)
        if max_val > 0:
            importance /= max_val

        return ExplanationResult(
            method="spike_attribution",
            importance_map=importance,
        )


class TemporalSaliency:
    """Perturbation-based temporal saliency.

    For each input spike, measure the change in output when that spike
    is removed. Spikes whose removal causes large output change are
    salient (important).

    Parameters
    ----------
    run_fn : Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]]
        Function that takes input spikes (T, N) and returns output
        spike counts or rates (N_output,).
    """

    def __init__(self, run_fn: Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]]):
        self.run_fn = run_fn

    def explain(
        self,
        spikes: np.ndarray[Any, Any],
        output_neuron: int = 0,
    ) -> ExplanationResult:
        """Compute perturbation-based saliency for each input spike.

        Parameters
        ----------
        spikes : np.ndarray[Any, Any]
            Shape (T, N).
        output_neuron : int, default=0

        Returns
        -------
        ExplanationResult
        """
        T, N = spikes.shape
        baseline_output = self.run_fn(spikes)
        if baseline_output.ndim > 0:
            baseline_val = float(baseline_output[output_neuron])
        else:
            baseline_val = float(baseline_output)

        importance = np.zeros((T, N))

        # Find spike locations to perturb
        spike_locs = np.argwhere(spikes > 0)

        for t, n in spike_locs:
            perturbed = spikes.copy()
            perturbed[t, n] = 0
            perturbed_output = self.run_fn(perturbed)
            if perturbed_output.ndim > 0:
                new_val = float(perturbed_output[output_neuron])
            else:
                new_val = float(perturbed_output)
            importance[t, n] = abs(baseline_val - new_val)

        max_val = importance.max()
        if max_val > 0:
            importance /= max_val

        return ExplanationResult(
            method="temporal_saliency",
            importance_map=importance,
        )


class CausalImportance:
    """Causal importance via forward intervention.

    Silence each neuron (clamp to zero) across all timesteps and
    measure the impact on classification output. Builds a per-neuron
    causal importance score.

    Parameters
    ----------
    run_fn : Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]]
        Function that takes input spikes (T, N) and returns output (N_output,).
    """

    def __init__(self, run_fn: Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]]):
        self.run_fn = run_fn

    def explain(
        self,
        spikes: np.ndarray[Any, Any],
        output_neuron: int = 0,
    ) -> ExplanationResult:
        """Compute causal importance by silencing each neuron.

        Parameters
        ----------
        spikes : np.ndarray[Any, Any]
            Shape (T, N).
        output_neuron : int, default=0

        Returns
        -------
        ExplanationResult
            Its importance_map has the shape (1, N).
        """
        T, N = spikes.shape
        baseline_output = self.run_fn(spikes)
        if baseline_output.ndim > 0:
            baseline_val = float(baseline_output[output_neuron])
        else:
            baseline_val = float(baseline_output)

        neuron_importance = np.zeros(N)

        for n in range(N):
            silenced = spikes.copy()
            silenced[:, n] = 0
            silenced_output = self.run_fn(silenced)
            if silenced_output.ndim > 0:
                new_val = float(silenced_output[output_neuron])
            else:
                new_val = float(silenced_output)
            neuron_importance[n] = abs(baseline_val - new_val)

        max_val = neuron_importance.max()
        if max_val > 0:
            neuron_importance /= max_val

        importance_map = np.tile(neuron_importance, (1, 1))

        return ExplanationResult(
            method="causal_importance",
            importance_map=importance_map,
        )
