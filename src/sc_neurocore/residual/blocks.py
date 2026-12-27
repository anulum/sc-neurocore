# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SNN residual blocks

"""Residual blocks for deep spiking networks, for the forward pass in NumPy.

`MembraneShortcutBlock` is the basic block of MS-ResNet (Hu et al., IEEE Transactions on
Neural Networks and Learning Systems, 2024): the shortcut carries the summed input of the
neurons past every spike. `SEWBlock` follows the spike-element-wise block (Fang et al.,
NeurIPS 2021): the shortcut carries spikes.

The blocks have random weights, no batch normalisation and no gradients.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class MembraneShortcutBlock:
    """Residual block whose shortcut adds to the input of the next neurons.

    The input fires a first layer of neurons, its spikes go through `W1` to a second layer,
    and the spikes of that one through `W2` to the output, where the input itself is added.
    No neuron stands behind the sum, so the shortcuts of a stack form one way without a
    threshold. A neuron adds up its input, leaks, and starts again at zero after a spike.

    Parameters
    ----------
    n_features : int
        Width of the input and of the output.
    threshold : float, default=1.0
        Potential at which a neuron fires.
    tau_mem : float, default=10.0
        Time constant of the leak in steps; the potential keeps `exp(-1 / tau_mem)`.
    seed : int, default=42
        Seed of the random weights.
    """

    def __init__(
        self, n_features: int, threshold: float = 1.0, tau_mem: float = 10.0, seed: int = 42
    ) -> None:
        self.n_features = n_features
        self.threshold = threshold
        self.tau_mem = tau_mem

        rng = np.random.RandomState(seed)
        scale = np.sqrt(2.0 / n_features)
        self.W1: np.ndarray[Any, Any] = rng.randn(n_features, n_features) * scale
        self.W2: np.ndarray[Any, Any] = rng.randn(n_features, n_features) * scale
        self._v_first: np.ndarray[Any, Any] = np.zeros(n_features)
        self._v_second: np.ndarray[Any, Any] = np.zeros(n_features)

    def forward(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Run one time step.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            Input of the first neurons: spikes, or the output of the block before.

        Returns
        -------
        np.ndarray[Any, Any]
            The input plus `W2` times the spikes of the second neurons. These are numbers and
            not spikes: the input of the next block or of a layer of neurons.
        """
        first, self._v_first = self._fire(self._v_first, x)
        second, self._v_second = self._fire(self._v_second, self.W1 @ first)
        output: np.ndarray[Any, Any] = x + self.W2 @ second
        return output

    def _fire(
        self, potential: np.ndarray[Any, Any], drive: np.ndarray[Any, Any]
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Return the spikes of one layer and its potential after them."""
        potential = np.exp(-1.0 / self.tau_mem) * potential + drive
        fired = potential >= self.threshold
        return fired.astype(np.float64), np.where(fired, 0.0, potential)

    def reset(self) -> None:
        """Set the potentials of both layers to zero."""
        self._v_first = np.zeros(self.n_features)
        self._v_second = np.zeros(self.n_features)


class SEWBlock:
    """Spike-element-wise block: the input is added to the spikes.

    An output is 1 where the neuron fires or the input was 1. The paper adds without the limit
    at 1; the limit keeps the output a spike train.

    Parameters
    ----------
    n_features : int
        Width of the input and of the output.
    threshold : float, default=1.0
        Potential at which a neuron fires; it loses this much with a spike.
    seed : int, default=42
        Seed of the random weights.
    """

    def __init__(self, n_features: int, threshold: float = 1.0, seed: int = 42) -> None:
        self.n_features = n_features
        self.threshold = threshold
        rng = np.random.RandomState(seed)
        self.W: np.ndarray[Any, Any] = rng.randn(n_features, n_features) * np.sqrt(2.0 / n_features)
        self._v: np.ndarray[Any, Any] = np.zeros(n_features)

    def forward(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Run one time step.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            Spikes of the layer before.

        Returns
        -------
        np.ndarray[Any, Any]
            The spikes of the neurons plus the input, limited to 0 to 1.
        """
        h = self.W @ x
        self._v += h
        spikes: np.ndarray[Any, Any] = (self._v >= self.threshold).astype(np.float64)
        self._v -= spikes * self.threshold
        output: np.ndarray[Any, Any] = np.clip(spikes + x, 0, 1)
        return output

    def reset(self) -> None:
        """Reset the block membrane potential to zero."""
        self._v = np.zeros(self.n_features)


class DeepSNNStack:
    """Residual blocks of one kind behind one another.

    Parameters
    ----------
    n_features : int
        Width of every block.
    n_blocks : int, default=10
        Number of blocks; block number `i` draws its weights from the seed `42 + i`.
    block_type : str, default="ms"
        `ms` for `MembraneShortcutBlock`, `sew` for `SEWBlock`.

    Raises
    ------
    ValueError
        If the kind of block is neither `ms` nor `sew`.
    """

    def __init__(self, n_features: int, n_blocks: int = 10, block_type: str = "ms") -> None:
        if block_type not in ("ms", "sew"):
            raise ValueError(f"block_type must be 'ms' or 'sew', got {block_type!r}")
        self.blocks: list[MembraneShortcutBlock | SEWBlock] = []
        for i in range(n_blocks):
            if block_type == "ms":
                self.blocks.append(MembraneShortcutBlock(n_features, seed=42 + i))
            else:
                self.blocks.append(SEWBlock(n_features, seed=42 + i))

    def forward(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Run one time step through all blocks.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            Input of the first block.

        Returns
        -------
        np.ndarray[Any, Any]
            Output of the last block: spikes of a `sew` stack; of an `ms` stack the summed input
            for a layer of neurons behind it.
        """
        h = x
        for block in self.blocks:
            h = block.forward(h)
        return h

    def reset(self) -> None:
        """Reset the membrane potential of every block in the stack."""
        for block in self.blocks:
            block.reset()

    @property
    def n_blocks(self) -> int:
        """Return the number of residual blocks in the stack."""
        return len(self.blocks)

    @property
    def depth(self) -> int:
        """Return the number of weight matrices: two for a membrane block, one for a `sew` block."""
        return sum(2 if isinstance(block, MembraneShortcutBlock) else 1 for block in self.blocks)
