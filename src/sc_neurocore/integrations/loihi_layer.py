# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Integer layer of spiking neurons for Loihi

"""Integer layer of leaky integrate-and-fire neurons in the arithmetic of Loihi.

The module needs NumPy only, so that a converted layer can be checked without Lava and
without a chip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

#: What a neuron does after a spike: return to zero, or lose its threshold.
LoihiReset = Literal["zero", "subtract"]


@dataclass
class LoihiNetworkConfig:
    """Configuration for a deployed Loihi network.

    Attributes
    ----------
    n_inputs : int
        Number of inputs.
    n_outputs : int
        Number of neurons.
    weights : np.ndarray[Any, Any]
        Integer weights with shape ``(n_outputs, n_inputs)``.
    thresholds : np.ndarray[Any, Any]
        Integer threshold of each neuron, in the unit of the weights.
    weight_bits : int, default=8
        Bits of a weight, the sign included.
    weight_exp : int, default=0
        Power of two that the weights already contain.
    decay : int, default=128
        Share of the membrane that is left after one step, in units of 1/256.
    bias : np.ndarray[Any, Any] | None, default=None
        Integer current that each neuron receives in every step; none if not given.
    reset : LoihiReset, default='zero'
        What a neuron does after a spike: ``"zero"`` or ``"subtract"``.
    """

    n_inputs: int
    n_outputs: int
    weights: np.ndarray[Any, Any]
    thresholds: np.ndarray[Any, Any]
    weight_bits: int = 8
    weight_exp: int = 0
    decay: int = 128
    bias: np.ndarray[Any, Any] | None = None
    reset: LoihiReset = "zero"


def loihi_layer_step(
    config: LoihiNetworkConfig,
    membrane: npt.NDArray[np.int64],
    spikes: npt.ArrayLike,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Advance a layer by one step in integer arithmetic.

    The membrane decays to ``floor(membrane * decay / 256)`` and receives the weights of the
    inputs that spiked and the bias. A neuron whose membrane has reached its threshold
    spikes and is reset.

    Parameters
    ----------
    config : LoihiNetworkConfig
        The layer.
    membrane : npt.NDArray[np.int64]
        Membrane of each neuron after the step before; it is not changed.
    spikes : npt.ArrayLike
        Zero or one for each input.

    Returns
    -------
    npt.NDArray[np.int64]
        The new membranes.
    npt.NDArray[np.int64]
        The spikes, zero or one for each neuron.
    """
    current = config.weights.astype(np.int64) @ np.asarray(spikes, dtype=np.int64)
    if config.bias is not None:
        current = current + config.bias
    integrated = (np.asarray(membrane, dtype=np.int64) * config.decay) // 256 + current
    fired = integrated >= config.thresholds
    left = integrated - config.thresholds if config.reset == "subtract" else 0
    return np.where(fired, left, integrated), fired.astype(np.int64)
