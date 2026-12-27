# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SNN normalization layer implementations

"""Five batch normalisations for spiking networks, as forward computations in NumPy.

`ThresholdDependentBN`: Zheng et al., AAAI 2021. `PerTimestepBN`: Kim and Panda, Frontiers in
Neuroscience, 2021. `TemporalEffectiveBN`: Duan et al., NeurIPS 2022. `MembranePotentialBN`:
Guo et al., ICCV 2023. `TemporalAccumulatedBN`: Jiang et al., ICLR 2024.

There are no gradients: scales and shifts keep the values that they are given.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ThresholdDependentBN:
    """Normalise the input to the size of the threshold.

    The output is `gamma * threshold * (x - mean) / sqrt(var + eps) + beta`. The paper takes the
    mean and the variance over the samples of all steps: put them into one batch.

    Attributes
    ----------
    n_features : int
        Number of columns of the input.
    threshold : float, default=1.0
        Threshold of the neurons behind the layer.
    momentum : float, default=0.1
        Share of a batch in the running mean and variance.
    eps : float, default=1e-5
        Added to the variance.
    """

    n_features: int
    threshold: float = 1.0
    momentum: float = 0.1
    eps: float = 1e-5

    def __post_init__(self) -> None:
        """Start with a scale of one, a shift of zero and running values of 0 and 1."""
        self.gamma = np.ones(self.n_features)
        self.beta = np.zeros(self.n_features)
        self.running_mean = np.zeros(self.n_features)
        self.running_var = np.ones(self.n_features)

    def forward(self, x: np.ndarray[Any, Any], training: bool = True) -> np.ndarray[Any, Any]:
        """Normalise a batch.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            One row for each sample.
        training : bool, default=True
            Use the batch and move the running values towards it, or use the running values.

        Returns
        -------
        np.ndarray[Any, Any]
            The normalised batch.
        """
        if training:
            mean = x.mean(axis=0)
            var = x.var(axis=0)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        else:
            mean = self.running_mean
            var = self.running_var
        x_norm = (x - mean) / np.sqrt(var + self.eps)
        result: np.ndarray[Any, Any] = self.gamma * x_norm * self.threshold + self.beta
        return result


@dataclass
class PerTimestepBN:
    """Normalise every step with a mean, a variance, a scale and a shift of its own.

    Attributes
    ----------
    n_features : int
        Number of columns of the input.
    T : int
        Number of steps that have values of their own; a later step uses those of the last.
    eps : float, default=1e-5
        Added to the variance.
    """

    n_features: int
    T: int
    eps: float = 1e-5

    def __post_init__(self) -> None:
        """Start every step with a scale of one, a shift of zero and running values of 0 and 1."""
        self.gammas = [np.ones(self.n_features) for _ in range(self.T)]
        self.betas = [np.zeros(self.n_features) for _ in range(self.T)]
        self.running_means = [np.zeros(self.n_features) for _ in range(self.T)]
        self.running_vars = [np.ones(self.n_features) for _ in range(self.T)]

    def forward(
        self, x: np.ndarray[Any, Any], t: int, training: bool = True
    ) -> np.ndarray[Any, Any]:
        """Normalise the batch of one step.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            One row for each sample.
        t : int
            Number of the step, from zero.
        training : bool, default=True
            Use the batch and move the running values of the step towards it, or use these.

        Returns
        -------
        np.ndarray[Any, Any]
            The normalised batch.
        """
        t_idx = min(t, self.T - 1)
        if training:
            mean = x.mean(axis=0)
            var = x.var(axis=0)
            self.running_means[t_idx] = 0.9 * self.running_means[t_idx] + 0.1 * mean
            self.running_vars[t_idx] = 0.9 * self.running_vars[t_idx] + 0.1 * var
        else:
            mean = self.running_means[t_idx]
            var = self.running_vars[t_idx]
        x_norm = (x - mean) / np.sqrt(var + self.eps)
        result: np.ndarray[Any, Any] = self.gammas[t_idx] * x_norm + self.betas[t_idx]
        return result


@dataclass
class TemporalEffectiveBN:
    """Normalise all steps alike and weight each step with a factor.

    The output is `lambdas[t] * (gamma * (x - mean) / sqrt(var + eps) + beta)`. The running mean and
    variance cover all steps. In training a step is normalised with its own batch, because the
    steps arrive one by one; the paper uses the samples of all steps there too.

    Attributes
    ----------
    n_features : int
        Number of columns of the input.
    T : int
        Number of steps that have a factor of their own; a later step uses that of the last.
    eps : float, default=1e-5
        Added to the variance.
    """

    n_features: int
    T: int
    eps: float = 1e-5

    def __post_init__(self) -> None:
        """Start with scales and factors of one, a shift of zero and running values of 0 and 1."""
        self.gamma = np.ones(self.n_features)
        self.beta = np.zeros(self.n_features)
        self.lambdas = np.ones(self.T)
        self.running_mean = np.zeros(self.n_features)
        self.running_var = np.ones(self.n_features)

    def forward(
        self, x: np.ndarray[Any, Any], t: int, training: bool = True
    ) -> np.ndarray[Any, Any]:
        """Normalise the batch of one step.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            One row for each sample.
        t : int
            Number of the step, from zero.
        training : bool, default=True
            Use the batch and move the running values towards it, or use the running values.

        Returns
        -------
        np.ndarray[Any, Any]
            The normalised batch times the factor of the step.
        """
        if training:
            mean = x.mean(axis=0)
            var = x.var(axis=0)
            self.running_mean = 0.9 * self.running_mean + 0.1 * mean
            self.running_var = 0.9 * self.running_var + 0.1 * var
        else:
            mean = self.running_mean
            var = self.running_var
        x_norm = (x - mean) / np.sqrt(var + self.eps)
        t_idx = min(t, self.T - 1)
        result: np.ndarray[Any, Any] = self.lambdas[t_idx] * (self.gamma * x_norm + self.beta)
        return result


@dataclass
class MembranePotentialBN:
    """Normalise the membrane potential before it is compared with the threshold.

    After the training the normalisation moves into the threshold: see `fused_threshold`.

    Attributes
    ----------
    n_features : int
        Number of neurons.
    threshold : float, default=1.0
        Threshold for the normalised potential.
    momentum : float, default=0.1
        Share of a batch in the running mean and variance.
    eps : float, default=1e-5
        Added to the variance.
    """

    n_features: int
    threshold: float = 1.0
    momentum: float = 0.1
    eps: float = 1e-5

    def __post_init__(self) -> None:
        """Start with a scale of one, a shift of zero and running values of 0 and 1."""
        self.gamma = np.ones(self.n_features)
        self.beta = np.zeros(self.n_features)
        self.running_mean = np.zeros(self.n_features)
        self.running_var = np.ones(self.n_features)

    def forward(
        self, membrane: np.ndarray[Any, Any], training: bool = True
    ) -> np.ndarray[Any, Any]:
        """Normalise the potentials of a batch, or pass them on after the training.

        Parameters
        ----------
        membrane : np.ndarray[Any, Any]
            One row for each sample, or the potentials of a single one.
        training : bool, default=True
            Use the batch and move the running values towards it. Without training the potentials
            come back as they are, for a comparison with `fused_threshold`.

        Returns
        -------
        np.ndarray[Any, Any]
            The normalised potentials, or the given ones.
        """
        if training:
            mean = membrane.mean(axis=0) if membrane.ndim > 1 else membrane
            var = membrane.var(axis=0) if membrane.ndim > 1 else np.zeros_like(membrane)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
            norm = (membrane - mean) / np.sqrt(var + self.eps)
            result: np.ndarray[Any, Any] = self.gamma * norm + self.beta
            return result
        return membrane

    def fused_threshold(self) -> np.ndarray[Any, Any]:
        """Move the normalisation into the thresholds.

        Returns
        -------
        np.ndarray[Any, Any]
            One threshold for each neuron, `(threshold - beta) * sqrt(var + eps) / gamma + mean`
            with the running values. A scale below 1e-8 counts as 1e-8.
        """
        result: np.ndarray[Any, Any] = (self.threshold - self.beta) * np.sqrt(
            self.running_var + self.eps
        ) / np.clip(self.gamma, 1e-8, None) + self.running_mean
        return result


@dataclass
class TemporalAccumulatedBN:
    """Normalise every step with the mean and the variance of all inputs up to it.

    The output of step `t` is `scales[t] ** 2 * (gammas[t] * (x - mean) / sqrt(var + eps) + betas[t])`.
    Give the steps of a sample in their order and call `reset` before the next sample.

    Attributes
    ----------
    n_features : int
        Number of columns of the input.
    momentum : float, default=0.1
        Share of a batch in the running mean and variance.
    eps : float, default=1e-5
        Added to the variance.
    T : int, default=8
        Number of steps that have values of their own; a later step uses those of the last.
    """

    n_features: int
    momentum: float = 0.1
    eps: float = 1e-5
    T: int = 8

    def __post_init__(self) -> None:
        """Start every step with scales of one, a shift of zero and running values of 0 and 1."""
        self.gammas = [np.ones(self.n_features) for _ in range(self.T)]
        self.betas = [np.zeros(self.n_features) for _ in range(self.T)]
        self.scales = np.ones(self.T)
        self.running_means = [np.zeros(self.n_features) for _ in range(self.T)]
        self.running_vars = [np.ones(self.n_features) for _ in range(self.T)]
        self._step = 0
        self._count = 0
        self._mean: np.ndarray[Any, Any] = np.zeros(self.n_features)
        self._squares: np.ndarray[Any, Any] = np.zeros(self.n_features)

    def forward(self, x: np.ndarray[Any, Any], training: bool = True) -> np.ndarray[Any, Any]:
        """Normalise the batch of the next step.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            One row for each sample, or the features of a single one.
        training : bool, default=True
            Use the inputs since the last `reset` and move the running values of the step towards
            their mean and variance, or use the running values.

        Returns
        -------
        np.ndarray[Any, Any]
            The normalised batch.
        """
        t_idx = min(self._step, self.T - 1)
        self._step += 1
        if training:
            mean, var = self._take_in(np.atleast_2d(x))
            kept = 1 - self.momentum
            self.running_means[t_idx] = kept * self.running_means[t_idx] + self.momentum * mean
            self.running_vars[t_idx] = kept * self.running_vars[t_idx] + self.momentum * var
        else:
            mean = self.running_means[t_idx]
            var = self.running_vars[t_idx]
        x_norm = (x - mean) / np.sqrt(var + self.eps)
        result: np.ndarray[Any, Any] = self.scales[t_idx] ** 2 * (
            self.gammas[t_idx] * x_norm + self.betas[t_idx]
        )
        return result

    def _take_in(
        self, batch: np.ndarray[Any, Any]
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Add a batch and return the mean and the variance of all inputs since the last reset."""
        added, total = len(batch), self._count + len(batch)
        moved = batch.mean(axis=0) - self._mean
        self._mean = self._mean + moved * added / total
        self._squares = (
            self._squares + added * batch.var(axis=0) + moved**2 * self._count * added / total
        )
        self._count = total
        return self._mean, self._squares / total

    def reset(self) -> None:
        """Forget the inputs so far and begin again at the first step."""
        self._step = 0
        self._count = 0
        self._mean = np.zeros(self.n_features)
        self._squares = np.zeros(self.n_features)
