# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Learning layer with elastic weight consolidation

"""Learning layer that keeps the weights which earlier tasks need."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..layers.sc_learning_layer import SCLearningLayer


@dataclass
class EWC_SCLayer(SCLearningLayer):
    """Learning layer with elastic weight consolidation (Kirkpatrick et al. 2017).

    While a new task is learnt, each weight is pulled back to its value at the end of the earlier tasks.
    The pull is the gradient of the penalty of equation 3::

        ewc_lambda / 2 * sum(F * (w - w_star) ** 2)

    ``F`` is the diagonal of the Fisher information: how much the earlier tasks depend on each weight.

    Attributes
    ----------
    ewc_lambda : float, default=10.0
        Weight of the earlier tasks against the new one.

    Notes
    -----
    `fisher_info` and `star_weights` hold ``F`` and ``w_star``, one row per neuron. Several tasks add up:
    the sum of their penalties is again one penalty, with the sum of the ``F`` and the mean of the
    weights, each counted by its ``F``.
    """

    ewc_lambda: float = 10.0

    def __post_init__(self) -> None:
        """Build the layer without any task to protect."""
        super().__post_init__()
        self.fisher_info = np.zeros((self.n_neurons, self.n_inputs))
        self.star_weights = self.get_weights()

    def consolidate_task(self, gradients: np.ndarray[Any, Any] | None = None) -> None:
        """Protect the present weights; call it at the end of a task.

        Parameters
        ----------
        gradients : np.ndarray[Any, Any] | None, default=None
            Gradient of the log-likelihood of each sample of the task with respect to the weights, shape
            ``(samples, n_neurons, n_inputs)``. The mean of their squares is the Fisher information.
            None protects all weights alike, the plain quadratic penalty the paper compares with.

        Raises
        ------
        ValueError
            If the gradients have another shape, no sample or a value that is not finite.
        """
        weights = self.get_weights()
        importance = np.ones_like(weights)
        if gradients is not None:
            if gradients.shape[1:] != weights.shape or not len(gradients):
                raise ValueError(
                    f"gradients need the shape (samples, {self.n_neurons}, {self.n_inputs})"
                )
            if not np.isfinite(gradients).all():
                raise ValueError("gradients must be finite")
            importance = np.mean(np.square(gradients), axis=0)
        total = self.fisher_info + importance
        # A weight that no task needs may stay where it is.
        share = np.divide(importance, total, out=np.ones_like(total), where=total > 0)
        self.star_weights = self.star_weights + share * (weights - self.star_weights)
        self.fisher_info = total

    def apply_ewc_penalty(self, step_size: float = 0.01) -> float:
        """Pull the weights back towards those of the earlier tasks.

        The distance of each weight shrinks by ``exp(-step_size * ewc_lambda * F)``. This is the
        gradient descent on the penalty in the limit of small steps, so a large step cannot overshoot.

        Parameters
        ----------
        step_size : float, default=0.01
            Length of the step along the gradient of the penalty.

        Returns
        -------
        float
            The penalty before the step.
        """
        weights = self.get_weights()
        delta = weights - self.star_weights
        kept = np.exp(-step_size * self.ewc_lambda * self.fisher_info)
        pulled = np.clip(self.star_weights + kept * delta, self.w_min, self.w_max)
        for i, j in np.argwhere(pulled != weights):
            self.synapses[i][j].update_weight(float(pulled[i, j]))
        return float(0.5 * self.ewc_lambda * np.sum(self.fisher_info * delta**2))
