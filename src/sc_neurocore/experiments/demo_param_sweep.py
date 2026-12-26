# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Parameter sweep of the pattern classifier

"""Search layer size, duration and noise for the best pattern classification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.experiments import pattern_trials
from sc_neurocore.experiments.demo_pattern_classification_3class import PATTERNS, WEIGHTS
from sc_neurocore.experiments.pattern_trials import classify_patterns
from sc_neurocore.experiments.pattern_trials import nearest_centroid as nearest_centroid_multi

__all__ = ["SweepPoint", "demo", "nearest_centroid_multi", "run_pattern_trials"]


@dataclass(frozen=True)
class SweepPoint:
    """One setting of the sweep and its test accuracy.

    Attributes
    ----------
    n_neurons : int
        Neurons in the layer.
    steps : int
        Steps of one millisecond per presentation, and bits per stream.
    noise_std : float
        Standard deviation of the membrane noise.
    accuracy : float
        Share of test presentations with the right class.
    """

    n_neurons: int
    steps: int
    noise_std: float
    accuracy: float


def run_pattern_trials(
    label: int,
    x_inputs: Sequence[float],
    weight_values: Sequence[float],
    n_neurons: int,
    T: int,
    noise_std: float,
    n_trials: int,
    base_seed: int = 42,
) -> NDArray[np.float64]:
    """Present one pattern several times with streams as long as the presentation.

    Parameters
    ----------
    label : int
        Class of the pattern.
    x_inputs : Sequence[float]
        Input of each channel, from 0 to 0.1.
    weight_values : Sequence[float]
        Weight of each channel, from 0 to 1.
    n_neurons : int
        Neurons in the layer.
    T : int
        Steps of one millisecond per presentation, and bits per stream.
    noise_std : float
        Standard deviation of the membrane noise.
    n_trials : int
        Presentations.
    base_seed : int, default=42
        Seed of the whole set.

    Returns
    -------
    NDArray[np.float64]
        Firing rates in hertz, one row per presentation and one column per neuron.
    """
    return pattern_trials.run_pattern_trials(
        label, x_inputs, weight_values, n_neurons, T, n_trials, base_seed, noise_std, length=T
    )


def demo(
    n_neurons_grid: Sequence[int] = (5, 7, 10),
    steps_grid: Sequence[int] = (2500, 3000, 4000),
    noise_std_grid: Sequence[float] = (0.03, 0.05, 0.07),
    n_train: int = 12,
    n_test: int = 18,
) -> list[SweepPoint]:
    """Classify three patterns at every setting and print the best one.

    The full default sweep simulates 90 presentations at each of 27 settings. The
    best of many settings on one test set is optimistic: measure a chosen setting
    again on new presentations before relying on its figure.

    Parameters
    ----------
    n_neurons_grid : Sequence[int], default=(5, 7, 10)
        Layer sizes to try.
    steps_grid : Sequence[int], default=(2500, 3000, 4000)
        Durations to try.
    noise_std_grid : Sequence[float], default=(0.03, 0.05, 0.07)
        Noise levels to try.
    n_train : int, default=12
        Training presentations per pattern.
    n_test : int, default=18
        Test presentations per pattern.

    Returns
    -------
    list[SweepPoint]
        Every setting in the order of the sweep.
    """
    points = []
    for n_neurons, steps, noise_std in product(n_neurons_grid, steps_grid, noise_std_grid):
        result = classify_patterns(
            PATTERNS,
            WEIGHTS,
            n_train=n_train,
            n_test=n_test,
            n_neurons=n_neurons,
            T=steps,
            noise_std=noise_std,
            length=steps,
        )
        points.append(SweepPoint(n_neurons, steps, noise_std, result.accuracy))
        print(
            f"n_neurons={n_neurons}, steps={steps}, noise_std={noise_std}: "
            f"accuracy {result.accuracy * 100:.2f}%"
        )
    best = max(points, key=lambda point: point.accuracy)
    print(
        f"Best: n_neurons={best.n_neurons}, steps={best.steps}, "
        f"noise_std={best.noise_std}, accuracy {best.accuracy * 100:.2f}%"
    )
    return points


if __name__ == "__main__":
    demo()
