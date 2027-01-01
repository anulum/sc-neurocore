# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantization-aware training

"""Train SNNs through quantization using straight-through estimators.

The forward pass sees the rounded weights that the hardware will hold, and the gradient passes
the rounding unchanged.

Reference: QP-SNN (ICLR 2025), SpikeFit (EurIPS 2025)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Any

import numpy as np


def _ste_quantize(
    x: np.ndarray[Any, Any], bits: int, symmetric: bool = True
) -> np.ndarray[Any, Any]:
    """Return finite floating-point quantised values for a conceptual STE forward pass.

    Positive integral widths are required. One-bit symmetric quantisation uses
    the two extrema, assigning zero ties positively; an all-zero range stays
    zero. Empty arrays retain their shape. Widths above the binary64 mantissa
    precision return a copy because a finer grid cannot improve that precision.
    """
    if isinstance(bits, bool) or not isinstance(bits, Integral) or bits < 1:
        raise ValueError("bits must be a positive integer")
    values = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("weights must be finite")
    if values.size == 0 or bits > 53:
        return values.copy()
    n_levels = 2 ** int(bits)
    if symmetric:
        abs_max = float(np.abs(values).max())
        if bits == 1:
            return np.where(values >= 0, abs_max, -abs_max)
        scale = max(abs_max, 1e-8) / (n_levels // 2 - 1)
        quantised: np.ndarray[Any, Any] = np.round(values / scale) * scale
        return quantised
    x_min, x_max = float(values.min()), float(values.max())
    span = x_max - x_min
    if not math.isfinite(span):
        normaliser = max(abs(x_min), abs(x_max))
        normalised = _ste_quantize(values / normaliser, int(bits), symmetric=False)
        return np.clip(normalised, x_min / normaliser, x_max / normaliser) * normaliser
    scale = max(span, 1e-8) / (n_levels - 1)
    asymmetric_q: np.ndarray[Any, Any] = np.round((values - x_min) / scale) * scale + x_min
    return asymmetric_q


class TernaryWeights:
    """Ternary weight quantization: {-1, 0, +1}.

    94% memory reduction. Each weight is one of three values.
    Threshold-based: weights with |w| < threshold become 0.

    Parameters
    ----------
    threshold_ratio : float, default=0.7
        Fraction of mean(|w|) below which weights are zeroed.
    """

    def __init__(self, threshold_ratio: float = 0.7) -> None:
        """Set the mean-magnitude threshold ratio for ternary weights."""
        self.threshold_ratio = threshold_ratio

    def quantize(self, weights: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Map weights above or below the threshold to signed unit values."""
        threshold = self.threshold_ratio * np.mean(np.abs(weights))
        ternary = np.zeros_like(weights)
        ternary[weights > threshold] = 1.0
        ternary[weights < -threshold] = -1.0
        return ternary

    def sparsity(self, weights: np.ndarray[Any, Any]) -> float:
        """Return the fraction of weights mapped to zero by ternary quantisation."""
        t = self.quantize(weights)
        return float(np.mean(t == 0))


@dataclass
class QuantizedSNNLayer:
    """SNN layer with quantization-aware forward pass.

    During training: weights quantized in forward, full-precision in backward (STE).
    At export: weights are already at target precision.

    Parameters
    ----------
    n_inputs : int
    n_neurons : int
    weight_bits : int
        Target weight precision (2, 4, 8, 16).
    threshold : float
    tau_mem : float
    """

    n_inputs: int
    n_neurons: int
    weight_bits: int = 8
    threshold: float = 1.0
    tau_mem: float = 20.0

    def __post_init__(self) -> None:
        """Initialise reproducible floating weights and zero membrane state."""
        rng = np.random.RandomState(42)
        self.W = rng.randn(self.n_neurons, self.n_inputs) * np.sqrt(2.0 / self.n_inputs)
        self._v = np.zeros(self.n_neurons)

    def forward(self, x: np.ndarray[Any, Any], dt: float = 1.0) -> np.ndarray[Any, Any]:
        """Quantization-aware forward pass."""
        W_q = _ste_quantize(self.W, self.weight_bits)
        alpha = np.exp(-dt / self.tau_mem)
        current = W_q @ x
        self._v = alpha * self._v + (1 - alpha) * current
        spikes: np.ndarray[Any, Any] = (self._v >= self.threshold).astype(np.float64)
        self._v -= spikes * self.threshold
        return spikes

    def export_weights(self) -> np.ndarray[Any, Any]:
        """Export quantized weights for hardware deployment."""
        return _ste_quantize(self.W, self.weight_bits)

    def reset(self) -> None:
        """Clear membrane state without changing trained or exported weights."""
        self._v = np.zeros(self.n_neurons)


def quantize_aware_train_step(
    layer: QuantizedSNNLayer,
    x: np.ndarray[Any, Any],
    target: np.ndarray[Any, Any],
    lr: float = 0.01,
) -> dict[str, object]:
    """One QAT training step with STE.

    Parameters
    ----------
    layer : QuantizedSNNLayer
    x : np.ndarray[Any, Any]
        Shape (n_inputs,).
    target : np.ndarray[Any, Any]
        Shape (n_neurons,).
    lr : float, default=0.01

    Returns
    -------
    dict[str, object]
        The keys ``output`` and ``loss``.
    """
    output = layer.forward(x)
    error = output - target
    loss = 0.5 * float(np.sum(error**2))

    # STE: gradient flows through quantization as if it weren't there
    grad_W = np.outer(error, x)
    layer.W -= lr * grad_W

    return {"output": output, "loss": loss}
