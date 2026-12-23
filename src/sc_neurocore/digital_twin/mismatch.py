# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FPGA mismatch simulation for hardware-aware training

"""Change weights, thresholds and time steps the way imperfect hardware does.

Digital circuits, FPGAs included, only round: every copy of a design computes the same. The other
imperfections are those of analogue and mixed-signal circuits, whose neurons and synapses differ
from one another. The defaults are examples, not measurements of a device.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class FPGAMismatchModel:
    """Rounding, and random variation of weights, thresholds and time steps.

    Each call draws new variations from one random stream, as if for another chip.

    Attributes
    ----------
    quantization_bits : int, default=16
        Bits of a signed fixed-point number, half of them fraction bits. 16 bits are Q8.8.
    weight_cv : float, default=0.02
        Standard deviation of the factor by which a weight differs.
    threshold_cv : float, default=0.05
        Standard deviation of the factor by which a threshold differs.
    clock_jitter_pct : float, default=0.01
        Standard deviation of the length of a time step, as a share of the step.
    seed : int, default=42
        Seed of the random stream.
    """

    quantization_bits: int = 16
    weight_cv: float = 0.02
    threshold_cv: float = 0.05
    clock_jitter_pct: float = 0.01
    seed: int = 42

    def __post_init__(self) -> None:
        """Start the random stream of the imperfections from the seed."""
        self._rng = np.random.RandomState(self.seed)

    def quantize(self, values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Round to the fixed-point grid and limit to the range of the format.

        Parameters
        ----------
        values : np.ndarray[Any, Any]
            Numbers of any size.

        Returns
        -------
        np.ndarray[Any, Any]
            The nearest numbers that the format holds.
        """
        scale = 1 << (self.quantization_bits // 2)
        largest = (1 << (self.quantization_bits - 1)) - 1
        quantized: np.ndarray[Any, Any] = (
            np.clip(np.round(values * scale), -largest - 1, largest) / scale
        )
        return quantized

    def perturb_weights(self, weights: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Multiply every weight by its own random factor and round the result.

        Parameters
        ----------
        weights : np.ndarray[Any, Any]
            Weights as trained.

        Returns
        -------
        np.ndarray[Any, Any]
            Weights of one chip.
        """
        noise = self._rng.normal(0, self.weight_cv, weights.shape)
        return self.quantize(weights * (1.0 + noise))

    def perturb_thresholds(self, thresholds: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Multiply every threshold by its own random factor and round the result.

        Parameters
        ----------
        thresholds : np.ndarray[Any, Any]
            Thresholds as designed.

        Returns
        -------
        np.ndarray[Any, Any]
            Thresholds of one chip.
        """
        noise = self._rng.normal(0, self.threshold_cv, thresholds.shape)
        return self.quantize(thresholds * (1.0 + noise))

    def jitter_timing(self, n_steps: int) -> np.ndarray[Any, Any]:
        """Draw the length of each time step relative to the ideal one.

        Parameters
        ----------
        n_steps : int
            Number of steps.

        Returns
        -------
        np.ndarray[Any, Any]
            Factors around 1, limited to 0.9 to 1.1.
        """
        jitter = self._rng.normal(1.0, self.clock_jitter_pct, n_steps)
        return np.clip(jitter, 0.9, 1.1)

    def apply_to_network_weights(
        self, weights: list[np.ndarray[Any, Any]]
    ) -> list[np.ndarray[Any, Any]]:
        """Disturb and round the weight matrices of a network.

        Parameters
        ----------
        weights : list[np.ndarray[Any, Any]]
            One matrix for each layer.

        Returns
        -------
        list[np.ndarray[Any, Any]]
            The matrices of one chip.
        """
        return [self.perturb_weights(w) for w in weights]

    def mismatch_report(self, weights: list[np.ndarray[Any, Any]]) -> dict[str, object]:
        """Compare the weights with those of a newly drawn chip.

        Parameters
        ----------
        weights : list[np.ndarray[Any, Any]]
            One matrix for each layer.

        Returns
        -------
        dict[str, object]
            Mean and largest absolute difference, the number of weights and the settings.
        """
        perturbed = self.apply_to_network_weights(weights)
        total_params = sum(w.size for w in weights)
        total_error = sum(np.abs(w - p).sum() for w, p in zip(weights, perturbed))
        max_error = max(np.abs(w - p).max() for w, p in zip(weights, perturbed))
        return {
            "total_parameters": total_params,
            "mean_absolute_error": float(total_error / max(total_params, 1)),
            "max_absolute_error": float(max_error),
            "weight_cv": self.weight_cv,
            "threshold_cv": self.threshold_cv,
            "quantization_bits": self.quantization_bits,
        }
