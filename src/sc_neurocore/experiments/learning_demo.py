# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Learning Demo

"""Watch the weights of a layer grow while a pattern is shown.

Pattern A drives the first five inputs, pattern B the last five. A synapse changes only
while its input is active, and it grows when its neuron fires at the same time. The
inputs are strong enough to make the neurons fire in nearly every step, so all weights of
the active half rise to their limit. The layer has nothing that stops them there.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from numpy.typing import NDArray

from sc_neurocore.layers.sc_learning_layer import SCLearningLayer

PATTERN_A = (0.8,) * 5 + (0.0,) * 5
PATTERN_B = (0.0,) * 5 + (0.8,) * 5


def run_learning_experiment(epochs: int = 5, length: int = 256) -> NDArray[np.float64]:
    """Show pattern A, then pattern B, and record the weights.

    Parameters
    ----------
    epochs : int, default=5
        Epochs for each pattern.
    length : int, default=256
        Steps of an epoch.

    Returns
    -------
    NDArray[np.float64]
        Weights at the start and after every epoch, of shape
        ``(2 * epochs + 1, 2 neurons, 10 inputs)``.
    """
    layer = SCLearningLayer(n_inputs=10, n_neurons=2, learning_rate=0.05, length=length)
    history = [layer.get_weights()]
    for name, pattern in (("A", PATTERN_A), ("B", PATTERN_B)):
        for _ in range(epochs):
            layer.run_epoch(pattern)
            weights = layer.get_weights()
            history.append(weights)
            first, second = weights[:, :5].mean(), weights[:, 5:].mean()
            print(f"Pattern {name}: mean weights {first:.3f} (A half), {second:.3f} (B half)")
    return np.array(history)


def learning_figure(history: NDArray[np.float64]) -> Figure:
    """Draw every weight over the epochs, one plot per neuron.

    Parameters
    ----------
    history : NDArray[np.float64]
        Result of :func:`run_learning_experiment`.

    Returns
    -------
    Figure
        The figure, which can be saved to a file.
    """
    figure = Figure(figsize=(12, 5), layout="tight")
    plots = figure.subplots(1, history.shape[1], sharey=True, squeeze=False)[0]
    for neuron, axes in enumerate(plots):
        axes.plot(history[:, neuron, :5], color="tab:blue")
        axes.plot(history[:, neuron, 5:], color="tab:orange", linestyle="--")
        axes.set_title(f"Neuron {neuron}: inputs of A (solid) and of B (dashed)")
        axes.set_xlabel("Epoch")
        axes.set_ylabel("Weight")
    return figure


def main(argv: Sequence[str] | None = None) -> None:
    """Run the experiment and save its figure.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments without the program name. By default those of the process.
    """
    parser = argparse.ArgumentParser(description="Record the weights of a learning layer.")
    parser.add_argument("--output", type=Path, default=Path("stdp_learning_result.png"))
    arguments = parser.parse_args(argv)
    learning_figure(run_learning_experiment()).savefig(arguments.output)
    print(f"Figure written to {arguments.output}")


if __name__ == "__main__":
    main()
