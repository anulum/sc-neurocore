# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike-based self-supervised learning

"""Learning from spikes without labels: a contrastive loss and a local rule.

`SpikeContrastiveLoss` compares two views of the same samples. `CSDPRule` strengthens a layer
for real samples and weakens it for spoilt ones, each the less the better the layer already
tells them apart (Ororbia, Science Advances 10, 2024).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _finite_scalar(value: float, name: str, *, positive: bool = False) -> float:
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    if positive and scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    if not positive and scalar < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return scalar


def _as_float_matrix(values: np.ndarray[Any, Any], name: str) -> FloatArray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array")
    if matrix.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _as_float_vector(values: np.ndarray[Any, Any], name: str) -> FloatArray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _as_weight_matrix(values: np.ndarray[Any, Any]) -> FloatArray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("weights must be a 2-D array")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("weights must contain only finite values")
    return matrix


class SpikeContrastiveLoss:
    """InfoNCE contrastive loss adapted for spike representations.

    Computes similarity between spike-rate vectors from two augmented
    views of the same input. Positive pairs = same input, different
    augmentation. Negative pairs = different inputs.

    Parameters
    ----------
    temperature : float, default=0.5
        Contrastive temperature scaling.
    """

    def __init__(self, temperature: float = 0.5) -> None:
        self.temperature = _finite_scalar(temperature, "temperature", positive=True)

    def compute(
        self,
        view_a: np.ndarray[Any, Any],
        view_b: np.ndarray[Any, Any],
    ) -> float:
        """Compute contrastive loss for a batch of spike-rate pairs.

        Parameters
        ----------
        view_a : np.ndarray[Any, Any]
            Spike rates from augmentation A, one row for each sample.
        view_b : np.ndarray[Any, Any]
            Spike rates from augmentation B, with the same samples in the same rows.

        Returns
        -------
        float
            Mean InfoNCE loss. Single-item batches return ``0.0`` because no
            in-batch negatives are available.

        Raises
        ------
        ValueError
            If either view is not a finite 2-D array with the same shape.
        """
        view_a_matrix = _as_float_matrix(view_a, "view_a")
        view_b_matrix = _as_float_matrix(view_b, "view_b")
        if view_a_matrix.shape != view_b_matrix.shape:
            raise ValueError("view_a and view_b must have the same shape")

        batch = view_a_matrix.shape[0]
        if batch < 2:
            return 0.0

        a_norm = view_a_matrix / np.clip(
            np.linalg.norm(view_a_matrix, axis=1, keepdims=True),
            1e-8,
            None,
        )
        b_norm = view_b_matrix / np.clip(
            np.linalg.norm(view_b_matrix, axis=1, keepdims=True),
            1e-8,
            None,
        )

        sim = a_norm @ b_norm.T / self.temperature
        exp_sim = np.exp(sim - sim.max(axis=1, keepdims=True))
        log_prob = np.log(
            np.clip(
                np.diag(exp_sim) / exp_sim.sum(axis=1),
                1e-10,
                None,
            )
        )
        return -float(log_prob.mean())


@dataclass
class CSDPRule:
    """Contrastive signal-dependent plasticity for the weights of one layer.

    The goodness of an answer is the sum of its squared activities. A layer takes a sample for a
    real one with the probability `p = 1 / (1 + exp(threshold - goodness))`. The update is the
    product of the activities before and behind a connection, times how wrong that is: `1 - p`
    for a real sample, `p` for a spoilt one. So the weights settle when the goodness of real
    samples is above the threshold and that of spoilt ones below it.

    The paper takes activity traces behind the connection, and depresses the connections from
    silent inputs to active neurons. Here you choose the activities, and a real sample takes the
    share `decay` of every weight away.

    Attributes
    ----------
    lr : float, default=0.01
        Learning rate.
    decay : float, default=0.001
        Share of the weights that a real sample takes away.
    threshold : float, default=10.0
        Goodness at which a sample counts as real with a probability of one half.
    """

    lr: float = 0.01
    decay: float = 0.001
    threshold: float = 10.0

    def __post_init__(self) -> None:
        """Validate the scalar learning-rule parameters."""
        self.lr = _finite_scalar(self.lr, "lr")
        self.decay = _finite_scalar(self.decay, "decay")
        self.threshold = _finite_scalar(self.threshold, "threshold")

    def modulated(self, activations: np.ndarray[Any, Any], *, positive: bool) -> FloatArray:
        """Weight the activities of the layer with the contrastive signal.

        Parameters
        ----------
        activations : np.ndarray[Any, Any]
            Activities behind the connections.
        positive : bool
            Whether the sample is a real one.

        Returns
        -------
        FloatArray
            The activities times `1 - p` for a real sample or `p` for a spoilt one.
        """
        values = np.asarray(activations, dtype=np.float64)
        excess = self.goodness(values) - self.threshold
        signal = np.exp(-np.logaddexp(0.0, excess if positive else -excess))
        result: FloatArray = signal * values
        return result

    def positive_update(
        self,
        weights: np.ndarray[Any, Any],
        pre_spikes: np.ndarray[Any, Any],
        post_spikes: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, Any]:
        """Strengthen the connections between activities of a real sample.

        Parameters
        ----------
        weights : np.ndarray[Any, Any]
            Weights with the shape `(n_post, n_pre)`.
        pre_spikes : np.ndarray[Any, Any]
            Activities before the connections.
        post_spikes : np.ndarray[Any, Any]
            Activities behind them.

        Returns
        -------
        np.ndarray[Any, Any]
            New weights, `W + lr * (1 - p) * outer(post, pre) - decay * W`.
        """
        weights_matrix, pre_vector, post_vector = self._validate_update_inputs(
            weights,
            pre_spikes,
            post_spikes,
        )
        signal = self.modulated(post_vector, positive=True)
        dW = self.lr * np.outer(signal, pre_vector) - self.decay * weights_matrix
        return weights_matrix + dW

    def negative_update(
        self,
        weights: np.ndarray[Any, Any],
        pre_spikes: np.ndarray[Any, Any],
        post_spikes: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, Any]:
        """Weaken the connections between activities of a spoilt sample.

        Parameters
        ----------
        weights : np.ndarray[Any, Any]
            Weights with the shape `(n_post, n_pre)`.
        pre_spikes : np.ndarray[Any, Any]
            Activities before the connections.
        post_spikes : np.ndarray[Any, Any]
            Activities behind them.

        Returns
        -------
        np.ndarray[Any, Any]
            New weights, `W - lr * p * outer(post, pre)`.
        """
        weights_matrix, pre_vector, post_vector = self._validate_update_inputs(
            weights,
            pre_spikes,
            post_spikes,
        )
        dW = -self.lr * np.outer(self.modulated(post_vector, positive=False), pre_vector)
        return weights_matrix + dW

    def contrastive_step(
        self,
        weights: np.ndarray[Any, Any],
        pos_pre: np.ndarray[Any, Any],
        pos_post: np.ndarray[Any, Any],
        neg_pre: np.ndarray[Any, Any],
        neg_post: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, Any]:
        """Learn from one real and then from one spoilt sample.

        Parameters
        ----------
        weights : np.ndarray[Any, Any]
            Weights with the shape `(n_post, n_pre)`.
        pos_pre : np.ndarray[Any, Any]
            Activities before the connections for the real sample.
        pos_post : np.ndarray[Any, Any]
            Activities behind them for the real sample.
        neg_pre : np.ndarray[Any, Any]
            Activities before the connections for the spoilt sample.
        neg_post : np.ndarray[Any, Any]
            Activities behind them for the spoilt sample.

        Returns
        -------
        np.ndarray[Any, Any]
            New weights after both updates.
        """
        w = self.positive_update(weights, pos_pre, pos_post)
        w = self.negative_update(w, neg_pre, neg_post)
        return w

    def goodness(self, activations: np.ndarray[Any, Any]) -> float:
        """Return the sum of the squared activities.

        Parameters
        ----------
        activations : np.ndarray[Any, Any]
            Activities of any shape.

        Returns
        -------
        float
            Large for a sample that the layer takes for a real one.

        Raises
        ------
        ValueError
            If an activity is not finite.
        """
        values = np.asarray(activations, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("activations must contain only finite values")
        return float(np.sum(values**2))

    @staticmethod
    def _validate_update_inputs(
        weights: np.ndarray[Any, Any],
        pre_spikes: np.ndarray[Any, Any],
        post_spikes: np.ndarray[Any, Any],
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        weights_matrix = _as_weight_matrix(weights)
        pre_vector = _as_float_vector(pre_spikes, "pre_spikes")
        post_vector = _as_float_vector(post_spikes, "post_spikes")
        expected_shape = (post_vector.shape[0], pre_vector.shape[0])
        if weights_matrix.shape != expected_shape:
            raise ValueError("weights must have shape (len(post_spikes), len(pre_spikes))")
        return weights_matrix, pre_vector, post_vector
