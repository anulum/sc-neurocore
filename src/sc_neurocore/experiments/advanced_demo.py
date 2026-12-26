# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Advanced Demo

"""Load weights, fuse two modalities and stop each inference when it has settled.

Weights from another framework go into a stochastic layer. Audio and video features are
fused, the layer adds up short bitstreams until its estimate is steady, and a text
dashboard shows the rates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.dashboard.text_dashboard import SCDashboard
from sc_neurocore.layers.fusion import SCFusionLayer
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.utils.adaptive import AdaptiveInference
from sc_neurocore.utils.model_bridge import SCBridge


@dataclass(frozen=True)
class AdaptiveResult:
    """One inference.

    Attributes
    ----------
    rates : NDArray[np.float64]
        Estimate of the mean product of input and weight for each neuron, from 0 to 1. The
        weights are streams of 64 bits that stay the same, so that each counts as the share
        of ones in its stream, and more input bits do not remove that error.
    bits : int
        Bits per stream that the inference took.
    """

    rates: NDArray[np.float64]
    bits: int


def loaded_layer(weights: NDArray[np.float64]) -> VectorizedSCLayer:
    """Load a weight matrix into a layer with short streams.

    Parameters
    ----------
    weights : NDArray[np.float64]
        Weights of any range, one row per neuron. The bridge scales them to [0, 1].

    Returns
    -------
    VectorizedSCLayer
        Layer with 64 bits per stream.
    """
    layer = VectorizedSCLayer(n_inputs=weights.shape[1], n_neurons=weights.shape[0], length=64)
    SCBridge.load_from_state_dict({"dense.weight": weights}, {"dense": layer})
    return layer


def adaptive_rates(
    layer: VectorizedSCLayer, inputs: NDArray[np.float64], tolerance: float = 0.005
) -> AdaptiveResult:
    """Add up streams until the mean rate is steady.

    Parameters
    ----------
    layer : VectorizedSCLayer
        Layer with short streams.
    inputs : NDArray[np.float64]
        Inputs from 0 to 1.
    tolerance : float, default=0.005
        Largest difference between three checks, which are four streams apart.

    Returns
    -------
    AdaptiveResult
        The rates and the bits that they took, between 1,088 and 16,384.
    """
    total = np.zeros(layer.n_neurons)
    streams = 0

    def estimate() -> float:
        nonlocal total, streams
        total = total + layer.forward(inputs)
        streams += 1
        return float(total.mean()) / (streams * layer.n_inputs)

    AdaptiveInference(
        check_interval=4, tolerance=tolerance, min_length=8, max_length=256
    ).run_adaptive(estimate)
    return AdaptiveResult(total / (streams * layer.n_inputs), streams * layer.length)


def run_advanced_demo(steps: int = 10) -> list[AdaptiveResult]:
    """Run the fused inferences and show each on the dashboard.

    Parameters
    ----------
    steps : int, default=10
        Inferences. Every third one, from the first, gets an empty input.

    Returns
    -------
    list[AdaptiveResult]
        One result per inference.
    """
    layer = loaded_layer(np.random.normal(0.0, 1.0, (5, 10)))
    fusion = SCFusionLayer(
        input_dims={"audio": 10, "visual": 10}, fusion_weights={"audio": 0.3, "visual": 0.7}
    )
    dashboard = SCDashboard(n_neurons=5)
    results = []
    for step in range(steps):
        level = 0.0 if step % 3 == 0 else 1.0
        features = {name: level * np.random.random(10) for name in ("audio", "visual")}
        result = adaptive_rates(layer, fusion.forward(features))
        results.append(result)
        dashboard.update(result.rates.tolist(), step)
        print(f"Bits per stream: {result.bits}")
    return results


if __name__ == "__main__":
    run_advanced_demo()
