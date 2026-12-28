# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NAS search space definition

"""The networks that a search may combine: depth, widths, neuron models, lengths and delays."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Architecture:
    """One network of the space, layer by layer from the first to the output.

    Attributes
    ----------
    n_inputs : int
        Inputs of the first layer.
    layer_widths : list[int]
        Neurons of each layer.
    neuron_types : list[str]
        Neuron model of each layer.
    bitstream_lengths : list[int]
        Length of the bitstreams of each layer.
    delay_ranges : list[int]
        Largest delay of each layer in time steps.
    fitness_accuracy : float, default=0.0
        Accuracy, written by the search.
    fitness_luts : int, default=0
        Estimated LUTs, written by the search.
    fitness_energy_nj : float, default=0.0
        Estimated energy of an inference in nanojoules, written by the search.
    dominates_count : int, default=0
        Not written by the search; kept for programs that set it.
    fitness_multipliers : int, default=0
        Estimated hardware multipliers, written by the search.
    """

    n_inputs: int
    layer_widths: list[int]
    neuron_types: list[str]
    bitstream_lengths: list[int]
    delay_ranges: list[int]
    fitness_accuracy: float = 0.0
    fitness_luts: int = 0
    fitness_energy_nj: float = 0.0
    dominates_count: int = 0
    fitness_multipliers: int = 0

    @property
    def n_layers(self) -> int:
        """Return the number of layers, the output layer included."""
        return len(self.layer_widths)

    @property
    def layer_sizes(self) -> list[tuple[int, int]]:
        """Return the number of inputs and of neurons of each layer."""
        return list(zip([self.n_inputs, *self.layer_widths], self.layer_widths, strict=False))

    @property
    def total_params(self) -> int:
        """Return the number of weights when every layer is fully connected."""
        return sum(n_in * n_out for n_in, n_out in self.layer_sizes)

    @property
    def genes(self) -> tuple[tuple[int, str, int, int], ...]:
        """Return width, neuron model, length and delay of each layer. Copies have equal genes."""
        return tuple(
            zip(
                self.layer_widths,
                self.neuron_types,
                self.bitstream_lengths,
                self.delay_ranges,
                strict=True,
            )
        )


NEURON_CHOICES = [
    "StochasticLIFNeuron",
    "SCIzhikevichNeuron",
    "HomeostaticLIFNeuron",
    "FixedPointLIFNeuron",
]

WIDTH_CHOICES = [8, 16, 32, 64, 128, 256]
L_CHOICES = [32, 64, 128, 256, 512]
DELAY_CHOICES = [0, 1, 2, 4, 8]


@dataclass
class SearchSpace:
    """What a search may choose for each layer.

    Attributes
    ----------
    n_inputs : int
        Inputs of the network.
    n_outputs : int
        Width of the output layer, which is fixed.
    min_layers : int, default=1
        Fewest layers, the output layer included; 1 is a network without a hidden layer.
    max_layers : int, default=4
        Most layers, the output layer included.
    width_choices : list[int], default=field(default_factory=lambda: list(WIDTH_CHOICES))
        Widths of a hidden layer.
    neuron_choices : list[str], default=field(default_factory=lambda: list(NEURON_CHOICES))
        Neuron models.
    L_choices : list[int], default=field(default_factory=lambda: list(L_CHOICES))
        Lengths of a bitstream.
    delay_choices : list[int], default=field(default_factory=lambda: list(DELAY_CHOICES))
        Largest delays in time steps.

    Raises
    ------
    ValueError
        If the numbers of layers are no range from 1 up, or a list of choices is empty.
    """

    n_inputs: int
    n_outputs: int
    min_layers: int = 1
    max_layers: int = 4
    width_choices: list[int] = field(default_factory=lambda: list(WIDTH_CHOICES))
    neuron_choices: list[str] = field(default_factory=lambda: list(NEURON_CHOICES))
    L_choices: list[int] = field(default_factory=lambda: list(L_CHOICES))
    delay_choices: list[int] = field(default_factory=lambda: list(DELAY_CHOICES))

    def __post_init__(self) -> None:
        """Refuse a space that holds no network."""
        if not 1 <= self.min_layers <= self.max_layers:
            raise ValueError("min_layers must be at least 1 and at most max_layers")
        for name in ("width_choices", "neuron_choices", "L_choices", "delay_choices"):
            if not getattr(self, name):
                raise ValueError(f"{name} must not be empty")

    def _random_layer(self, rng: np.random.RandomState) -> tuple[int, str, int, int]:
        """Draw width, neuron model, length and delay of a hidden layer."""
        return (
            int(rng.choice(self.width_choices)),
            str(rng.choice(self.neuron_choices)),
            int(rng.choice(self.L_choices)),
            int(rng.choice(self.delay_choices)),
        )

    def _architecture(self, layers: list[tuple[int, str, int, int]]) -> Architecture:
        """Return the network of these layers; the last one gets the width of the output."""
        widths, neurons, lengths, delays = (list(column) for column in zip(*layers, strict=True))
        return Architecture(
            n_inputs=self.n_inputs,
            layer_widths=[*widths[:-1], self.n_outputs],
            neuron_types=neurons,
            bitstream_lengths=lengths,
            delay_ranges=delays,
        )

    def random_architecture(self, rng: np.random.RandomState) -> Architecture:
        """Draw a network: first its depth, then every layer.

        Parameters
        ----------
        rng : np.random.RandomState
            Source of the random numbers.

        Returns
        -------
        Architecture
            The network, not evaluated.
        """
        depth = int(rng.randint(self.min_layers, self.max_layers + 1))
        return self._architecture([self._random_layer(rng) for _ in range(depth)])

    def mutate(self, arch: Architecture, rng: np.random.RandomState) -> Architecture:
        """Return the network with one thing changed.

        One property of one layer is drawn again, or a hidden layer is added or taken out as far as
        the space allows it. The width of the output layer stays.

        Parameters
        ----------
        arch : Architecture
            Network to start from; it is not changed.
        rng : np.random.RandomState
            Source of the random numbers.

        Returns
        -------
        Architecture
            The new network, not evaluated.
        """
        layers = list(arch.genes)
        changes = ["neuron", "length", "delay"]
        if len(layers) > 1:
            changes.append("width")
        if len(layers) > self.min_layers:
            changes.append("remove")
        if len(layers) < self.max_layers:
            changes.append("add")
        change = str(rng.choice(changes))

        fresh = self._random_layer(rng)
        if change == "add":
            layers.insert(int(rng.randint(0, len(layers))), fresh)
        elif change == "remove":
            del layers[int(rng.randint(0, len(layers) - 1))]
        elif change == "width":
            i = int(rng.randint(0, len(layers) - 1))
            layers[i] = (fresh[0], *layers[i][1:])
        else:
            i = int(rng.randint(0, len(layers)))
            width, neuron, length, delay = layers[i]
            layers[i] = (
                width,
                fresh[1] if change == "neuron" else neuron,
                fresh[2] if change == "length" else length,
                fresh[3] if change == "delay" else delay,
            )
        return self._architecture(layers)

    def crossover(
        self, a: Architecture, b: Architecture, rng: np.random.RandomState
    ) -> Architecture:
        """Return a network whose layers come from one or the other parent at random.

        Parameters
        ----------
        a : Architecture
            One parent.
        b : Architecture
            The other parent.
        rng : np.random.RandomState
            Source of the random numbers.

        Returns
        -------
        Architecture
            The new network, not evaluated.

        Raises
        ------
        ValueError
            If the parents have different numbers of layers.
        """
        if a.n_layers != b.n_layers:
            raise ValueError(f"parents have {a.n_layers} and {b.n_layers} layers")
        return self._architecture(
            [
                one if rng.random_sample() < 0.5 else other
                for one, other in zip(a.genes, b.genes, strict=True)
            ]
        )

    @property
    def space_size(self) -> int:
        """Return the number of networks when no choice stands twice in a list."""
        layer = len(self.neuron_choices) * len(self.L_choices) * len(self.delay_choices)
        return sum(
            layer**depth * len(self.width_choices) ** (depth - 1)
            for depth in range(self.min_layers, self.max_layers + 1)
        )
