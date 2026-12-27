# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Network-wide homeostatic regulation

"""Homeostatic regulation of a network: thresholds, learning rate and a sleep phase for the weights.

The sleep phase draws every weight towards a target size, as Massey et al. (arXiv:2601.08447, 2026)
do between phases of learning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


_MAX_RANDOM_SEED = 2**32 - 1


def _validate_real_scalar(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    lower_open: bool = False,
    upper_open: bool = False,
) -> float:
    """Return a finite real scalar after rejecting bool aliases and bounds drift."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real scalar")

    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and (scalar <= minimum if lower_open else scalar < minimum):
        qualifier = "greater than" if lower_open else "at least"
        raise ValueError(f"{name} must be {qualifier} {minimum:g}")
    if maximum is not None and (scalar >= maximum if upper_open else scalar > maximum):
        qualifier = "less than" if upper_open else "at most"
        raise ValueError(f"{name} must be {qualifier} {maximum:g}")
    return scalar


def _validate_finite_numeric_array(
    name: str,
    value: object,
    *,
    ndim: int | None = None,
    non_empty: bool = False,
    non_negative: bool = False,
) -> np.ndarray[Any, Any]:
    """Return a finite numeric array after enforcing shape and value contracts."""
    if not isinstance(value, np.ndarray):
        raise ValueError(f"{name} must be a numpy array")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional array")
    if non_empty and value.size == 0:
        raise ValueError(f"{name} must be a non-empty array")
    if np.issubdtype(value.dtype, np.bool_) or not np.issubdtype(value.dtype, np.number):
        raise ValueError(f"{name} must be a finite numeric array")
    if not bool(np.all(np.isfinite(value))):
        raise ValueError(f"{name} must be finite")
    if non_negative and bool(np.any(value < 0.0)):
        raise ValueError(f"{name} must be non-negative")
    return value


def _ei_ratio(weights: list[np.ndarray[Any, Any]]) -> float:
    """Return how much larger the excitation of all weights is than their inhibition."""
    excitation = sum(float(w[w > 0].sum()) for w in weights)
    inhibition = -sum(float(w[w < 0].sum()) for w in weights)
    if inhibition > 0.0:
        return excitation / inhibition
    return math.inf if excitation > 0.0 else math.nan


def _validate_seed(seed: int) -> int:
    """Return a NumPy RandomState seed after rejecting bool aliases and wraparound."""
    if type(seed) is not int or not 0 <= seed <= _MAX_RANDOM_SEED:
        raise ValueError("seed must be an integer in [0, 4294967295]")
    return seed


@dataclass
class StabilityMetrics:
    """Network stability measurements.

    Attributes
    ----------
    mean_firing_rate : float, default=0.0
        Mean firing rate of the population (spikes per step).
    rate_variance : float, default=0.0
        Variance of the rates over the neurons.
    ei_ratio : float, default=math.nan
        Sum of the positive weights over the sum of the sizes of the negative ones; infinite without a
        negative weight and NaN without weights.
    weight_norm : float, default=0.0
        Mean Frobenius norm of the weight arrays.
    is_stable : bool, default=True
        Whether the mean rate lies in its band.
    adjustments_made : list[str], default=field(default_factory=list)
        What the regulator changed.
    """

    mean_firing_rate: float = 0.0
    rate_variance: float = 0.0
    ei_ratio: float = math.nan
    weight_norm: float = 0.0
    is_stable: bool = True
    adjustments_made: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Render a multi-line human-readable network-stability report.

        Returns
        -------
        str
            Text report containing stability status, firing-rate statistics,
            E/I ratio, weight norm, and any applied regulation actions.
        """
        status = "STABLE" if self.is_stable else "UNSTABLE"
        ratio = "not measured" if math.isnan(self.ei_ratio) else f"{self.ei_ratio:.2f}"
        lines = [
            f"Network Stability: {status}",
            f"  Mean firing rate: {self.mean_firing_rate:.4f}",
            f"  Rate variance: {self.rate_variance:.4f}",
            f"  E/I ratio: {ratio}",
            f"  Weight norm: {self.weight_norm:.4f}",
        ]
        if self.adjustments_made:
            lines.append(f"  Adjustments: {', '.join(self.adjustments_made)}")
        return "\n".join(lines)


class NetworkRegulator:
    """Network-wide homeostatic regulator.

    Compares the mean firing rate with its target and moves all thresholds by one step, but none
    below a lowest value; lowers the learning rate when the rates of the neurons lie far apart.
    Weights are measured, not changed.

    Parameters
    ----------
    target_rate : float, default=0.1
        Target mean firing rate (spikes per step).
    rate_tolerance : float, default=0.5
        Acceptable deviation from target (fraction).
    threshold_step : float, default=0.01
        Per-step threshold adjustment magnitude.
    lr_scale_factor : float, default=0.95
        Multiplicative LR adjustment factor.
    min_threshold : float, default=0.01
        Lowest value to which a threshold is moved. A threshold of 0 would let a neuron at rest
        fire without input. Give a value of your own where thresholds are not counted from rest,
        for instance in millivolts.
    max_spread : float, default=2.0
        Largest standard deviation of the rates over the neurons, in units of their mean, that
        leaves the learning rate as it is. Neurons that are either silent or equally busy exceed 2
        when fewer than a fifth of them fire.
    """

    def __init__(
        self,
        target_rate: float = 0.1,
        rate_tolerance: float = 0.5,
        threshold_step: float = 0.01,
        lr_scale_factor: float = 0.95,
        min_threshold: float = 0.01,
        max_spread: float = 2.0,
    ) -> None:
        self.target_rate = _validate_real_scalar("target_rate", target_rate, minimum=0.0)
        self.rate_tolerance = _validate_real_scalar(
            "rate_tolerance",
            rate_tolerance,
            minimum=0.0,
            maximum=1.0,
        )
        self.threshold_step = _validate_real_scalar(
            "threshold_step",
            threshold_step,
            minimum=0.0,
        )
        self.lr_scale_factor = _validate_real_scalar(
            "lr_scale_factor",
            lr_scale_factor,
            minimum=0.0,
            maximum=1.0,
            lower_open=True,
        )
        self.min_threshold = _validate_real_scalar("min_threshold", min_threshold)
        self.max_spread = _validate_real_scalar("max_spread", max_spread, minimum=0.0)

    def regulate(
        self,
        firing_rates: np.ndarray[Any, Any],
        thresholds: np.ndarray[Any, Any],
        learning_rate: float,
        weights: list[np.ndarray[Any, Any]] | None = None,
    ) -> tuple[np.ndarray[Any, Any], float, StabilityMetrics]:
        """Apply homeostatic regulation.

        Parameters
        ----------
        firing_rates : np.ndarray[Any, Any]
            Current per-neuron firing rates.
        thresholds : np.ndarray[Any, Any]
            Current per-neuron thresholds, none below ``min_threshold``.
        learning_rate : float
            Current learning rate.
        weights : list[np.ndarray[Any, Any]] | None, default=None
            Weight matrices for norm monitoring.

        Returns
        -------
        tuple[np.ndarray[Any, Any], float, StabilityMetrics]
            New thresholds, new learning rate and what was measured and changed.

        Raises
        ------
        ValueError
            If a threshold lies below ``min_threshold`` or an argument is malformed.
        """
        self._validate_regulate_inputs(firing_rates, thresholds, learning_rate, weights)
        if bool(np.any(thresholds < self.min_threshold)):
            raise ValueError(
                f"regulate thresholds go down to {float(thresholds.min()):g}, below min_threshold "
                f"{self.min_threshold:g}; set min_threshold to the lowest one your neurons may have"
            )

        mean_rate = float(firing_rates.mean())
        rate_var = float(firing_rates.var())
        metrics = StabilityMetrics(
            mean_firing_rate=mean_rate,
            rate_variance=rate_var,
        )

        if weights:
            norms = [float(np.linalg.norm(w)) for w in weights]
            metrics.weight_norm = float(np.mean(norms))
            metrics.ei_ratio = _ei_ratio(weights)

        new_thresholds = thresholds.astype(np.float64)
        new_lr = learning_rate

        lo = self.target_rate * (1 - self.rate_tolerance)
        hi = self.target_rate * (1 + self.rate_tolerance)

        # Too active → raise thresholds
        if mean_rate > hi:
            new_thresholds += self.threshold_step
            metrics.adjustments_made.append(f"thresholds +{self.threshold_step:.3f}")
            metrics.is_stable = False

        # Too quiet → lower thresholds
        elif mean_rate < lo:
            new_thresholds = np.maximum(new_thresholds - self.threshold_step, self.min_threshold)
            lowered = bool(np.any(new_thresholds < thresholds))
            metrics.adjustments_made.append(
                f"thresholds -{self.threshold_step:.3f}"
                if lowered
                else "thresholds at their lowest"
            )
            metrics.is_stable = False

        # Rates far apart → reduce LR
        if math.sqrt(rate_var) > self.max_spread * mean_rate:
            new_lr *= self.lr_scale_factor
            metrics.adjustments_made.append(f"lr *{self.lr_scale_factor}")

        return new_thresholds, new_lr, metrics

    @staticmethod
    def _validate_regulate_inputs(
        firing_rates: np.ndarray[Any, Any],
        thresholds: np.ndarray[Any, Any],
        learning_rate: float,
        weights: list[np.ndarray[Any, Any]] | None,
    ) -> None:
        _validate_finite_numeric_array(
            "regulate firing_rates",
            firing_rates,
            ndim=1,
            non_empty=True,
            non_negative=True,
        )
        _validate_finite_numeric_array(
            "regulate thresholds",
            thresholds,
            ndim=1,
            non_empty=True,
        )
        if thresholds.shape != firing_rates.shape:
            raise ValueError("regulate thresholds must match firing_rates shape")
        _validate_real_scalar("regulate learning_rate", learning_rate, minimum=0.0)
        if weights is not None:
            for weight in weights:
                _validate_finite_numeric_array(
                    "weights",
                    weight,
                    non_empty=True,
                )


class SleepConsolidation:
    """Sleep phase that draws every weight towards a target size (Massey et al., 2026, equation 4).

    A weight keeps its sign, and weights keep their order: large ones shrink, small ones grow, and one
    of size 0 stays. In the paper the network also runs on noise alone during the sleep; that part is
    the caller's.

    Parameters
    ----------
    decay_exponent : float, default=0.9
        Exponent of the power law for one whole phase, from 0 (every weight takes the target size) to
        1 (no change). A phase of ``n`` steps with the exponent ``x`` of the paper has ``x**n``.
    noise_amplitude : float, default=0.01
        Standard deviation of the Gaussian noise added to every weight.
    duration_fraction : float, default=0.1
        Share of the epochs with a sleep phase. It sets the schedule and not the strength.
    target_weight : float, default=0.2
        Size to which the weights are drawn; the default is that of the paper.
    """

    def __init__(
        self,
        decay_exponent: float = 0.9,
        noise_amplitude: float = 0.01,
        duration_fraction: float = 0.1,
        target_weight: float = 0.2,
    ) -> None:
        self.decay_exponent = _validate_real_scalar(
            "decay_exponent",
            decay_exponent,
            minimum=0.0,
            maximum=1.0,
        )
        self.noise_amplitude = _validate_real_scalar(
            "noise_amplitude",
            noise_amplitude,
            minimum=0.0,
        )
        self.duration_fraction = _validate_real_scalar(
            "duration_fraction",
            duration_fraction,
            minimum=0.0,
            maximum=1.0,
            lower_open=True,
        )
        self.target_weight = _validate_real_scalar(
            "target_weight",
            target_weight,
            minimum=0.0,
            lower_open=True,
        )

    def apply(
        self,
        weights: list[np.ndarray[Any, Any]],
        seed: int = 42,
    ) -> list[np.ndarray[Any, Any]]:
        """Apply one sleep phase to the weights.

        Parameters
        ----------
        weights : list[np.ndarray[Any, Any]]
            Non-empty finite numeric weight arrays.
        seed : int, default=42
            Seed of the noise, from 0 to ``2**32 - 1``.

        Returns
        -------
        list[np.ndarray[Any, Any]]
            New arrays with the weights ``target * (|w| / target)**exponent`` and the noise.

        Raises
        ------
        ValueError
            If there is no weight, a weight is not finite or the seed is out of its range.
        """
        self._validate_weights(weights)
        rng = np.random.RandomState(_validate_seed(seed))
        rested = []
        for w in weights:
            size = self.target_weight * (np.abs(w) / self.target_weight) ** self.decay_exponent
            rested.append(np.sign(w) * size + rng.randn(*w.shape) * self.noise_amplitude)
        return rested

    def should_sleep(self, epoch: int, total_epochs: int) -> bool:
        """Determine if this epoch should include a sleep phase.

        Parameters
        ----------
        epoch : int
            Zero-based epoch index.
        total_epochs : int
            Positive total epoch count for caller-side schedule validation.

        Returns
        -------
        bool
            ``True`` when the epoch is a positive multiple of the interval
            implied by ``duration_fraction``.

        Raises
        ------
        ValueError
            If the epoch is negative or the number of epochs is not positive.
        """
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if type(total_epochs) is not int or total_epochs <= 0:
            raise ValueError("epoch total_epochs must be a positive integer")

        interval = max(1, int(1.0 / self.duration_fraction))
        return epoch > 0 and epoch % interval == 0

    @staticmethod
    def _validate_weights(weights: list[np.ndarray[Any, Any]]) -> None:
        if not isinstance(weights, list) or len(weights) == 0:
            raise ValueError("weights must be a non-empty list of numpy arrays")
        for weight in weights:
            if isinstance(weight, np.ndarray) and weight.size == 0:
                raise ValueError("weights must contain non-empty arrays")
            _validate_finite_numeric_array("weights", weight, non_empty=True)
