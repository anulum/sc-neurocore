# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC dense layer with integrated STDP learning

"""Stochastic-computing dense layer with integrated STDP learning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from typing import Any
import numpy as np

from ..synapses.stochastic_stdp import StochasticSTDPSynapse
from ..neurons.stochastic_lif import StochasticLIFNeuron
from ..recorders.spike_recorder import BitstreamSpikeRecorder
from ..utils.bitstreams import BitstreamEncoder
from ..constants import STDP_LEARNING_RATE, STDP_LTD_RATIO, LAYER_DEFAULT_LENGTH


@dataclass
class SCLearningLayer:
    """SC dense layer with integrated STDP learning.

    Each neuron has one synapse per input. In every step in which an input bit is 1, the weight
    grows by ``learning_rate`` times the weight span when the neuron fires, and shrinks by
    ``ltd_ratio`` times that amount when it does not (asymmetry after Bi & Poo 1998). The bits
    of inputs and weights and the noise of the neurons are random; the size of a step is not.

    Attributes
    ----------
    n_inputs : int
        Number of inputs.
    n_neurons : int
        Number of neurons.
    w_min : float, default=0.0
        Lower bound of the weights.
    w_max : float, default=1.0
        Upper bound of the weights.
    learning_rate : float, default=STDP_LEARNING_RATE
        Growth of a weight in one step, as a share of the weight span.
    ltd_ratio : float, default=STDP_LTD_RATIO
        Loss of a weight in one step, as a share of the growth.
    length : int, default=LAYER_DEFAULT_LENGTH
        Steps in one epoch, the length of the bitstreams.
    base_seed : int | None, default=None
        Seed of the initial weights and of every draw. Layers with the same seed, 0 included,
        do the same. ``None`` takes fresh randomness. The generator of NumPy is not used.
    """

    n_inputs: int
    n_neurons: int
    w_min: float = 0.0
    w_max: float = 1.0
    learning_rate: float = STDP_LEARNING_RATE
    ltd_ratio: float = STDP_LTD_RATIO
    length: int = LAYER_DEFAULT_LENGTH
    base_seed: int | None = None

    def __post_init__(self) -> None:
        """Build the LIF neurons and their per-input STDP synapses."""
        # One independent seed for each consumer of random numbers.
        seeds = iter(
            np.random.SeedSequence(self.base_seed)
            .generate_state(1 + self.n_inputs + self.n_neurons * (1 + self.n_inputs))
            .tolist()
        )
        self._rng = np.random.default_rng(next(seeds))
        self.input_encoders = [
            BitstreamEncoder(x_min=0, x_max=1, length=self.length, seed=next(seeds))
            for _ in range(self.n_inputs)
        ]
        self.neurons = [StochasticLIFNeuron(seed=next(seeds)) for _ in range(self.n_neurons)]
        self.recorders = [BitstreamSpikeRecorder() for _ in range(self.n_neurons)]
        # synapses[neuron_idx][input_idx]
        self.synapses = [
            [
                StochasticSTDPSynapse(
                    w_min=self.w_min,
                    w_max=self.w_max,
                    w=self._rng.uniform(self.w_min, self.w_max),
                    learning_rate=self.learning_rate,
                    ltd_ratio=self.ltd_ratio,
                    length=self.length,
                    seed=next(seeds),
                )
                for _ in range(self.n_inputs)
            ]
            for _ in range(self.n_neurons)
        ]

    def run_epoch(self, input_values: Sequence[float]) -> np.ndarray[Any, Any]:
        """Run one bitstream epoch of duration ``length`` and return the spikes.

        Parameters
        ----------
        input_values : Sequence[float]
            One value in [0, 1] for each input, the share of ones in its bitstream.

        Returns
        -------
        np.ndarray[Any, Any]
            Spikes with the shape ``(n_neurons, length)``.

        Raises
        ------
        ValueError
            If the number of values is not ``n_inputs`` or a value is not finite.
        """
        arr = np.asarray(input_values, dtype=np.float64)
        if arr.shape != (self.n_inputs,):
            raise ValueError(
                f"input_values must have length n_inputs={self.n_inputs}, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("input_values must contain only finite real values.")

        input_bits = [
            encoder.encode(float(value))
            for encoder, value in zip(self.input_encoders, arr, strict=True)
        ]
        epoch_spikes = np.zeros((self.n_neurons, self.length), dtype=np.uint8)
        for t in range(self.length):
            active = [j for j in range(self.n_inputs) if input_bits[j][t]]
            for i, (neuron, synapses) in enumerate(zip(self.neurons, self.synapses, strict=True)):
                draws = self._rng.random(self.n_inputs)
                current = sum(draws[j] < synapses[j].effective_weight_probability() for j in active)
                spike = neuron.step(float(current))
                epoch_spikes[i, t] = spike
                self.recorders[i].record(spike)
                for j in active:
                    if spike:
                        synapses[j]._potentiate()
                    else:
                        synapses[j]._depress()
        return epoch_spikes

    def get_weights(self) -> np.ndarray[Any, Any]:
        """Return the dense weight matrix gathered from all synapses.

        Returns
        -------
        np.ndarray[Any, Any]
            Weights with the shape ``(n_neurons, n_inputs)``.
        """
        weights = np.zeros((self.n_neurons, self.n_inputs))
        for i in range(self.n_neurons):
            for j in range(self.n_inputs):
                weights[i, j] = self.synapses[i][j].w
        return weights
