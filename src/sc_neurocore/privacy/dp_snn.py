# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Differential privacy for spiking neural networks

"""Noise on single spikes, a sum of the privacy it costs, and a simple membership test.

Randomised response flips each entry of a spike raster with a known probability. That hides the
value of one entry: two rasters that differ in one spike give any output with a probability ratio of
at most e^epsilon. It does not hide a whole recording. Rasters that differ in k spikes have the
ratio e^(k*epsilon), so a recording of T steps and N neurons costs up to T*N*epsilon.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from sc_neurocore.core.bit_input import as_bit_array


@dataclass
class PrivacyAccountant:
    """Track cumulative privacy budget across training steps.

    Adds the epsilons of the steps (basic composition). The sum holds for the unit the steps protect:
    one spike for ``SpikeLevelDP.per_step_epsilon``.

    Attributes
    ----------
    target_epsilon : float, default=1.0
        Privacy budget limit.
    target_delta : float, default=1e-05
        Failure probability.
    """

    target_epsilon: float = 1.0
    target_delta: float = 1e-5
    _spent_epsilon: float = 0.0
    _steps: int = 0

    def record_step(self, step_epsilon: float) -> None:
        """Record privacy cost of one training step."""
        self._spent_epsilon += step_epsilon
        self._steps += 1

    @property
    def spent_epsilon(self) -> float:
        """Sum of the recorded epsilons."""
        return self._spent_epsilon

    @property
    def remaining_epsilon(self) -> float:
        """Part of the target that is left, never below 0."""
        return max(0.0, self.target_epsilon - self._spent_epsilon)

    @property
    def budget_exhausted(self) -> bool:
        """Whether the recorded steps have reached the target."""
        return self._spent_epsilon >= self.target_epsilon

    def summary(self) -> str:
        """Return the spent and the target budget as one line."""
        return (
            f"Privacy: epsilon={self._spent_epsilon:.4f}/{self.target_epsilon} "
            f"({self._steps} steps), delta={self.target_delta}"
        )


class SpikeLevelDP:
    """Random noise on the entries of a spike raster.

    ``"randomized_response"`` flips each entry with probability 1/(1+e^epsilon) and gives
    epsilon-differential privacy for one entry. ``"subsampling"`` drops each spike with that
    probability and gives none: a spike that comes through proves that there was one.

    Parameters
    ----------
    epsilon : float, default=1.0
        Sets the noise: a smaller value changes more entries.
    mechanism : str, default="randomized_response"
        ``"randomized_response"`` or ``"subsampling"``.
    seed : int | None, default=42
        Seed of the noise. Whoever knows it can draw the same noise and take it away, so a fixed
        seed is for tests and simulations only. ``None`` takes the seed from the operating system.

    Raises
    ------
    ValueError
        If the mechanism is unknown.
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        mechanism: str = "randomized_response",
        seed: int | None = 42,
    ) -> None:
        self.epsilon = epsilon
        self.mechanism = mechanism
        self._rng = np.random.RandomState(seed)

        # Compute noise parameter from epsilon
        if mechanism == "randomized_response":
            # Randomised response: flip each bit with probability p = 1/(1+e^epsilon)
            self.flip_prob = 1.0 / (1.0 + np.exp(epsilon))
        elif mechanism == "subsampling":
            # Keep each spike with probability q = e^epsilon / (1+e^epsilon)
            self.keep_prob = np.exp(epsilon) / (1.0 + np.exp(epsilon))
        else:
            raise ValueError(f"Unknown mechanism '{mechanism}'")

    def privatize(self, spikes: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Put the noise on a spike tensor.

        Parameters
        ----------
        spikes : np.ndarray[Any, Any]
            Shape (T, N) or (N,).
            Binary spike tensor.

        Returns
        -------
        np.ndarray[Any, Any]
            Same shape.
            Spikes with noise.

        Notes
        -----
        A called function raises ``ValueError`` if ``spikes`` holds something else than zeros and
        ones.
        """
        bits = as_bit_array(spikes, "spikes", allow_empty=True)
        if self.mechanism == "randomized_response":
            flip_mask = self._rng.random(spikes.shape) < self.flip_prob
            noisy = bits.astype(np.int8)
            noisy[flip_mask] = 1 - noisy[flip_mask]
            return noisy
        else:
            keep_mask = self._rng.random(spikes.shape) < self.keep_prob
            masked_spikes: np.ndarray[Any, Any] = (spikes * keep_mask).astype(spikes.dtype)
            return masked_spikes

    @property
    def per_step_epsilon(self) -> float:
        """Privacy cost of one call for one entry; infinite for subsampling, which protects nothing."""
        return math.inf if self.mechanism == "subsampling" else self.epsilon


class MembershipAudit:
    """Audit SNN for membership inference vulnerability.

    Tries one simple attack on a trained model: call a sample a member when the mean magnitude of the
    output is above the midpoint of the two groups. A high accuracy shows a leak. A low one shows only
    that this attack fails, not that the model is safe.

    Parameters
    ----------
    run_fn : Callable[..., Any]
        Model function: takes spikes (T, N) → output (N_out,).
    """

    def __init__(self, run_fn: Callable[..., Any]) -> None:
        self.run_fn = run_fn

    def audit(
        self,
        member_samples: list[np.ndarray[Any, Any]],
        non_member_samples: list[np.ndarray[Any, Any]],
    ) -> dict[str, Any]:
        """Run membership inference audit.

        Parameters
        ----------
        member_samples : list[np.ndarray[Any, Any]]
            Samples known to be in the training set.
        non_member_samples : list[np.ndarray[Any, Any]]
            Samples known to NOT be in the training set.

        Returns
        -------
        dict[str, Any]
            With the keys:
            - accuracy: share of samples the attack puts in the right group (0.5 = guessing)
            - member_confidence: mean output magnitude for members
            - non_member_confidence: mean output magnitude for non-members
            - vulnerable: bool, True if accuracy > 0.6
        """
        member_scores = [float(np.abs(self.run_fn(s)).mean()) for s in member_samples]
        non_member_scores = [float(np.abs(self.run_fn(s)).mean()) for s in non_member_samples]

        mean_member = float(np.mean(member_scores))
        mean_non = float(np.mean(non_member_scores))

        # Threshold-based inference: predict member if score > midpoint
        threshold = (mean_member + mean_non) / 2
        correct = 0
        total = len(member_scores) + len(non_member_scores)

        for s in member_scores:
            if s >= threshold:
                correct += 1
        for s in non_member_scores:
            if s < threshold:
                correct += 1

        accuracy = correct / max(total, 1)

        return {
            "accuracy": accuracy,
            "member_confidence": mean_member,
            "non_member_confidence": mean_non,
            "vulnerable": accuracy > 0.6,
        }
