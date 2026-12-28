# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Conversion of layers and networks to integer layers for Loihi

"""Convert layers and trained networks to integer layers for Loihi.

The conversion needs NumPy only and does not depend on Lava. A converted layer is calculated
with :func:`sc_neurocore.integrations.loihi_layer.loihi_layer_step`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt

from .loihi_layer import LoihiNetworkConfig, LoihiReset

#: The first number above the range of ``int64``.
_INT64_END = 2.0**63

#: What a stochastic weight means: the probability itself, or twice the probability less one.
WeightEncoding = Literal["unipolar", "bipolar"]


class _TrainedNetwork(Protocol):
    """Fully connected spiking network that exports its weights."""

    @property
    def lifs(self) -> Iterable[Any]: ...

    def to_sc_weights(self, *, encoding: str) -> Sequence[Mapping[str, Any]]: ...


def _largest_weight(weight_bits: int) -> int:
    """Return the largest weight of a signed number of this width."""
    if not 2 <= weight_bits <= 32:
        raise ValueError(f"weight_bits must be in [2, 32], got {weight_bits}")
    return (1 << (weight_bits - 1)) - 1


def export_weights_loihi(
    weights: np.ndarray[Any, Any],
    weight_bits: int = 8,
    weight_exp: int = 0,
    encoding: WeightEncoding = "bipolar",
) -> np.ndarray[Any, Any]:
    """Convert stochastic weights in [0, 1] to signed integers.

    Parameters
    ----------
    weights : np.ndarray[Any, Any]
        Probabilities of the weight bitstreams. Finite values outside [0, 1] are clipped.
    weight_bits : int, default=8
        Bits of a weight, the sign included.
    weight_exp : int, default=0
        The result is multiplied by ``2 ** weight_exp``.
    encoding : WeightEncoding, default='bipolar'
        A bipolar probability ``p`` stands for the weight ``2 * p - 1``: 0 becomes the
        most negative weight and 0.5 becomes zero. A unipolar probability is the weight.

    Returns
    -------
    np.ndarray[Any, Any]
        The weights as ``int32``.

    Raises
    ------
    ValueError
        If a weight is not finite, ``weight_exp`` is negative, a result leaves the range of
        ``int32``, or ``weight_bits`` or ``encoding`` is unknown.
    """
    largest = _largest_weight(weight_bits)
    if encoding not in ("unipolar", "bipolar"):
        raise ValueError(f"encoding must be 'unipolar' or 'bipolar', got {encoding!r}")
    if weight_exp < 0 or largest << weight_exp > np.iinfo(np.int32).max:
        raise ValueError(f"weight_exp {weight_exp} does not fit {weight_bits} bits in int32")
    probabilities = np.asarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("weights must be finite")
    probabilities = np.clip(probabilities, 0.0, 1.0)
    values = 2.0 * probabilities - 1.0 if encoding == "bipolar" else probabilities
    encoded: np.ndarray[Any, Any] = np.round(values * largest).astype(np.int32) << weight_exp
    return encoded


def loihi_threshold_from_sc(sc_threshold: float, weight_bits: int = 8) -> int:
    """Convert a threshold in the unit of the weights to the integer of the same scale.

    Parameters
    ----------
    sc_threshold : float
        Threshold; 1.0 equals the largest weight.
    weight_bits : int, default=8
        Bits of a weight, the sign included.

    Returns
    -------
    int
        The threshold in integer units.
    """
    return int(np.round(sc_threshold * _largest_weight(weight_bits)))


class SCtoLavaConverter:
    """Convert layers and trained networks to integer layers.

    Parameters
    ----------
    weight_bits : int, default=8
        Bits of a weight, the sign included.
    """

    def __init__(self, weight_bits: int = 8):
        _largest_weight(weight_bits)
        self.weight_bits = weight_bits

    def _integer_layer(
        self,
        weights: npt.NDArray[np.float64],
        bias: npt.NDArray[np.float64] | None,
        *,
        largest: float,
        threshold: float,
        decay: float,
        reset: LoihiReset,
    ) -> LoihiNetworkConfig:
        """Scale a layer so that the weight ``largest`` becomes the largest integer weight."""
        size = np.abs(weights)
        if not np.all(np.isfinite(weights)):
            raise ValueError("weights must be finite")
        if np.any(size > largest):
            raise ValueError(
                f"a weight of size {np.max(size):g} lies outside [-{largest:g}, {largest:g}]"
            )
        scale = _largest_weight(self.weight_bits) / largest
        if not abs(threshold * scale) < _INT64_END:
            raise ValueError(
                f"the threshold {threshold:g} does not fit 64 bits beside weights up to {largest:g}"
            )
        if bias is not None and not np.all(np.abs(bias * scale) < _INT64_END):
            raise ValueError("the bias must be finite and fit 64 bits in the unit of the weights")
        integer_threshold = round(threshold * scale)
        if integer_threshold < 1:
            raise ValueError(
                f"the threshold {threshold:g} rounds to {integer_threshold} beside weights up "
                f"to {largest:g}; more than {self.weight_bits} weight bits are needed"
            )
        integer_decay = round(decay * 256)
        if not 0 <= integer_decay <= 256:
            raise ValueError(f"the membrane decay must lie in [0, 1], got {decay:g}")
        n_outputs, n_inputs = weights.shape
        return LoihiNetworkConfig(
            n_inputs=n_inputs,
            n_outputs=n_outputs,
            weights=np.round(weights * scale).astype(np.int32),
            thresholds=np.full(n_outputs, integer_threshold),
            weight_bits=self.weight_bits,
            decay=integer_decay,
            bias=None if bias is None else np.round(bias * scale).astype(np.int64),
            reset=reset,
        )

    def convert_dense_layer(self, sc_layer: object) -> LoihiNetworkConfig:
        """Convert a dense stochastic layer.

        A ``VectorizedSCLayer`` sums products and has no neurons. Its weights keep their
        sign and a weight of 1.0 becomes the largest integer; each output receives a neuron
        with the threshold 1.0 that halves its membrane in every step.

        An ``SCDenseLayer`` has neurons. The integer layer receives the current that the
        layer's bitstreams carry on average for the spikes at its inputs, and the threshold,
        the leak and the reset of its neurons.

        Parameters
        ----------
        sc_layer : object
            A ``VectorizedSCLayer`` or an ``SCDenseLayer``.

        Returns
        -------
        LoihiNetworkConfig
            The integer layer.

        Raises
        ------
        TypeError
            If the object is no such layer.
        ValueError
            If a weight or a bias is not finite, or a weight of a ``VectorizedSCLayer`` lies
            outside [-1, 1]. If the neurons of an ``SCDenseLayer`` have noise or a reset
            voltage other than their voltage at rest, which the integer neuron does not
            have. If the threshold is too small for the width of the weights, or if the
            threshold or a bias needs more than 64 bits beside them.
        """
        if hasattr(sc_layer, "neurons") and hasattr(sc_layer, "weight_values"):
            return self._convert_neuron_layer(sc_layer)
        weights = getattr(sc_layer, "weights", None)
        if weights is None:
            raise TypeError(f"{type(sc_layer).__name__} is no dense stochastic layer")
        bias = getattr(sc_layer, "bias_values", None)
        return self._integer_layer(
            np.asarray(weights, dtype=np.float64),
            bias,
            largest=1.0,
            threshold=1.0,
            decay=0.5,
            reset="zero",
        )

    def _convert_neuron_layer(self, layer: Any) -> LoihiNetworkConfig:
        """Convert an ``SCDenseLayer`` with its neurons."""
        if not layer.neurons:
            raise ValueError("a layer without neurons cannot be converted")
        neuron = layer.neurons[0]
        if neuron.noise_std != 0.0:
            raise ValueError(
                f"the integer neuron has no noise, but noise_std is {neuron.noise_std:g}"
            )
        if neuron.v_reset != neuron.v_rest:
            raise ValueError(
                f"the integer neuron returns to rest, but v_reset is {neuron.v_reset:g} and "
                f"v_rest is {neuron.v_rest:g}"
            )
        values = np.atleast_2d(np.asarray(layer.weight_values, dtype=np.float64))
        probability = np.clip((values - layer.w_min) / (layer.w_max - layer.w_min), 0.0, 1.0)
        span = layer.y_max - layer.y_min
        if layer.sc_mode == "bipolar":
            weights = span * (2.0 * probability - 1.0) / values.shape[1]
            offset = layer.y_min + span * np.mean(1.0 - probability, axis=1)
        else:
            weights = span * probability / values.shape[1]
            offset = np.full(len(values), layer.y_min)
        gain = neuron.resistance * neuron.dt
        weights = np.broadcast_to(gain * weights, (layer.n_neurons, values.shape[1]))
        return self._integer_layer(
            weights,
            np.broadcast_to(gain * offset, (layer.n_neurons,)),
            largest=float(np.max(np.abs(weights))) or 1.0,
            threshold=neuron.v_threshold - neuron.v_rest,
            decay=1.0 - neuron.dt / neuron.tau_mem,
            reset="zero",
        )

    def convert_training_model(self, spiking_net: _TrainedNetwork) -> list[LoihiNetworkConfig]:
        """Convert a trained ``SpikingNet`` to one integer layer for each of its layers.

        Each layer keeps the weights, the bias, the threshold, the leak and the subtractive
        reset of its trained cells; the membrane decay is rounded to 1/256.

        Parameters
        ----------
        spiking_net : _TrainedNetwork
            The ``SpikingNet``. Its input must consist of spikes, zero or one.

        Returns
        -------
        list[LoihiNetworkConfig]
            One integer layer for each layer, in their order.

        Raises
        ------
        TypeError
            If the network is not fully connected, such as a ``ConvSpikingNet``.
        ValueError
            If a weight or a bias is not finite, or a threshold is too small for the width
            of the weights.
        """
        if not hasattr(spiking_net, "lifs"):
            raise TypeError(f"{type(spiking_net).__name__} is no fully connected spiking network")
        layers = spiking_net.to_sc_weights(encoding="bipolar")
        return [
            self._trained_layer(layer, cell)
            for layer, cell in zip(layers, spiking_net.lifs, strict=True)
        ]

    def _trained_layer(self, layer: Mapping[str, Any], cell: Any) -> LoihiNetworkConfig:
        """Convert one exported layer with its cell."""
        scale = float(layer["weight_scale"])
        bias = layer["bias"].cpu().numpy().astype(np.float64) if "bias" in layer else None
        return self._integer_layer(
            layer["weight"].cpu().numpy().astype(np.float64),
            bias,
            largest=1.0,
            threshold=float(cell.threshold.detach()) / scale,
            decay=float(cell.beta.detach()),
            reset="subtract",
        )
