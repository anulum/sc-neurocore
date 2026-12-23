# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SNN weight and structural pruning

"""Weight, structural, and stochastic-aware pruning for SNN model compression.

Weight pruning: zero out weights below a magnitude threshold.
Structural pruning: remove entire neurons that fire below an
activity threshold, reducing layer width.
Stochastic pruning: replace weights whose bitstream is nearly constant
by the constant, 0 or 1.

All methods reduce FPGA resource usage when combined with
Projection(weight_threshold=) for runtime sparsity exploitation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PruningReport:
    """Results of a pruning operation.

    Attributes
    ----------
    original_params : int
        Weights before the pruning.
    pruned_params : int
        Weights set to zero, or removed with their neuron.
    remaining_params : int
        The other weights.
    sparsity : float
        Share of the pruned weights, from 0 to 1.
    original_neurons : int, default=0
        Neurons before a structural pruning.
    pruned_neurons : int, default=0
        Neurons a structural pruning removed.
    constant_params : int, default=0
        Remaining weights that stochastic pruning set to 1 or -1.
    """

    original_params: int
    pruned_params: int
    remaining_params: int
    sparsity: float
    original_neurons: int = 0
    pruned_neurons: int = 0
    constant_params: int = 0


def prune_weights(
    weights: list[np.ndarray[Any, Any]],
    threshold: float = 0.01,
    method: str = "magnitude",
) -> tuple[list[np.ndarray[Any, Any]], PruningReport]:
    """Prune small weights from layer weight matrices.

    Parameters
    ----------
    weights : list[np.ndarray[Any, Any]]
        One weight matrix for each layer.
    threshold : float, default=0.01
        Largest magnitude that is set to zero, or the percentage of weights to set to zero.
    method : str, default='magnitude'
        ``percentile`` reads ``threshold`` as a percentage, from 0 to 100, of the nonzero weights
        of each layer; any other name reads it as a magnitude.

    Returns
    -------
    tuple[list[np.ndarray[Any, Any]], PruningReport]
        New matrices of the same shapes, and what was pruned.
    """
    pruned = []
    total_original = 0
    total_pruned = 0

    for w in weights:
        total_original += w.size
        w_copy = w.copy()

        if method == "percentile":
            abs_w = np.abs(w_copy)
            cutoff = np.percentile(abs_w[abs_w > 0], threshold) if np.any(abs_w > 0) else 0.0
            mask = abs_w <= cutoff
        else:
            mask = np.abs(w_copy) <= threshold

        w_copy[mask] = 0.0
        total_pruned += int(mask.sum())
        pruned.append(w_copy)

    remaining = total_original - total_pruned
    sparsity = total_pruned / max(total_original, 1)

    return pruned, PruningReport(
        original_params=total_original,
        pruned_params=total_pruned,
        remaining_params=remaining,
        sparsity=sparsity,
    )


def prune_neurons(
    weights: list[np.ndarray[Any, Any]],
    firing_rates: list[np.ndarray[Any, Any]] | None = None,
    activity_threshold: float = 0.001,
) -> tuple[list[np.ndarray[Any, Any]], PruningReport]:
    """Structural pruning: remove neurons with low firing rates.

    Removes entire rows from weight matrices (output neurons) and
    corresponding columns from the next layer's weight matrix (input
    connections). Reduces layer width, not just sparsity.

    Parameters
    ----------
    weights : list[np.ndarray[Any, Any]]
        One matrix for each layer, of shape ``(neurons, inputs)``.
    firing_rates : list[np.ndarray[Any, Any]] | None, default=None
        Firing rates of the neurons of each layer. A layer without rates is judged by the length of
        the weight vector of each neuron.
    activity_threshold : float, default=0.001
        Largest rate, or length, at which a neuron is removed. This holds for the last layer too,
        so outputs of the network can be removed.

    Returns
    -------
    tuple[list[np.ndarray[Any, Any]], PruningReport]
        New, smaller matrices, and what was pruned.
    """
    n_layers = len(weights)
    pruned_weights = [w.copy() for w in weights]
    total_neurons = sum(w.shape[0] for w in weights)
    neurons_pruned = 0

    for i in range(n_layers):
        w = pruned_weights[i]
        n_out = w.shape[0]

        if firing_rates is not None and i < len(firing_rates):
            importance = firing_rates[i]
        else:
            importance = np.linalg.norm(w, axis=1)

        keep_mask = importance > activity_threshold
        if keep_mask.all():
            continue

        n_removed = int((~keep_mask).sum())
        neurons_pruned += n_removed

        pruned_weights[i] = w[keep_mask]

        if i + 1 < n_layers:
            pruned_weights[i + 1] = pruned_weights[i + 1][:, keep_mask]

    total_remaining = total_neurons - neurons_pruned

    original_params = sum(w.size for w in weights)
    remaining_params = sum(w.size for w in pruned_weights)

    return pruned_weights, PruningReport(
        original_params=original_params,
        pruned_params=original_params - remaining_params,
        remaining_params=remaining_params,
        sparsity=(original_params - remaining_params) / max(original_params, 1),
        original_neurons=total_neurons,
        pruned_neurons=neurons_pruned,
    )


def prune_stochastic(
    weights: list[np.ndarray[Any, Any]],
    bitstream_length: int = 256,
    min_popcount_bits: float = 1.0,
) -> tuple[list[np.ndarray[Any, Any]], PruningReport]:
    """Replace weights whose bitstream is nearly constant by the constant.

    A weight ``w`` is the probability ``p = clip(|w|, 0, 1)`` of a one in its stream. A constant
    zero in its place loses ``p * bitstream_length`` ones, a constant one adds
    ``(1 - p) * bitstream_length``. When the nearer constant is wrong by fewer than
    ``min_popcount_bits`` ones, the weight becomes 0, or 1 with the sign of the weight. Either needs
    no random numbers, and a zero needs no gate either.

    Parameters
    ----------
    weights : list[np.ndarray[Any, Any]]
        Weight matrices; the magnitudes are probabilities.
    bitstream_length : int, default=256
        Bits of a stream. A longer stream shows smaller differences.
    min_popcount_bits : float, default=1.0
        Expected number of wrong ones from which on a weight stays as it is.

    Returns
    -------
    tuple[list[np.ndarray[Any, Any]], PruningReport]
        New matrices, and a report that counts the zeros as pruned and the weights set to 1 or -1
        as ``constant_params``.
    """
    pruned = []
    total_original = 0
    total_pruned = 0
    total_constant = 0

    for w in weights:
        total_original += w.size
        w_copy = w.copy()

        p = np.clip(np.abs(w_copy), 0.0, 1.0)
        constant = np.minimum(p, 1.0 - p) * bitstream_length < min_popcount_bits
        zeros = constant & (p < 0.5)
        ones = constant & ~zeros
        w_copy[zeros] = 0.0
        w_copy[ones] = np.sign(w_copy[ones])
        total_pruned += int(zeros.sum())
        total_constant += int(ones.sum())
        pruned.append(w_copy)

    remaining = total_original - total_pruned
    sparsity = total_pruned / max(total_original, 1)

    return pruned, PruningReport(
        original_params=total_original,
        pruned_params=total_pruned,
        remaining_params=remaining,
        sparsity=sparsity,
        constant_params=total_constant,
    )
