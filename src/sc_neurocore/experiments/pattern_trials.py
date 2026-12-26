# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pattern classification by firing rates

"""Classify input patterns by the firing rates of a stochastic dense layer.

The pattern demonstrations share this module. A pattern is presented to a fresh
:class:`~sc_neurocore.layers.sc_dense_layer.SCDenseLayer` several times, the firing
rates of its neurons form one sample per presentation, and a sample belongs to the
class with the nearest mean rate vector.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.layers.sc_dense_layer import SCDenseLayer

TRAIN_SEED = 42
TEST_SEED = 999


def run_pattern_trials(
    label: int,
    x_inputs: Sequence[float],
    weight_values: Sequence[float],
    n_neurons: int = 5,
    T: int = 2500,
    n_trials: int = 10,
    base_seed: int = 42,
    noise_std: float = 0.03,
    length: int = 4096,
) -> NDArray[np.float64]:
    """Present one pattern several times and return the firing rates.

    Every presentation draws its own bitstreams and membrane noise. The seeds of two
    presentations come from a hash of ``base_seed``, ``label`` and the trial number,
    because a layer derives the seeds of its channels by adding small offsets, and
    consecutive seeds would give neighbouring trials the same streams.

    Parameters
    ----------
    label : int
        Class of the pattern.
    x_inputs : Sequence[float]
        Input of each channel, from 0 to 0.1.
    weight_values : Sequence[float]
        Weight of each channel, from 0 to 1.
    n_neurons : int, default=5
        Neurons in the layer.
    T : int, default=2500
        Steps of one millisecond per presentation.
    n_trials : int, default=10
        Presentations.
    base_seed : int, default=42
        Seed of the whole set, by default that of the training sets. Test sets use another.
    noise_std : float, default=0.03
        Standard deviation of the membrane noise.
    length : int, default=4096
        Bits per stream. After its last bit a stream repeats that bit's current.

    Returns
    -------
    NDArray[np.float64]
        Firing rates in hertz, one row per presentation and one column per neuron.
    """
    rates = np.empty((n_trials, n_neurons), dtype=np.float64)
    for trial in range(n_trials):
        seed = int(np.random.SeedSequence((base_seed, label, trial)).generate_state(1)[0])
        layer = SCDenseLayer(
            n_neurons=n_neurons,
            x_inputs=x_inputs,
            weight_values=weight_values,
            x_min=0.0,
            x_max=0.1,
            w_min=0.0,
            w_max=1.0,
            length=length,
            y_min=0.0,
            y_max=0.1,
            dt_ms=1.0,
            neuron_params={
                "v_rest": 0.0,
                "v_reset": 0.0,
                "v_threshold": 1.0,
                "tau_mem": 25.0,
                "noise_std": noise_std,
                "resistance": 1.0,
            },
            base_seed=seed,
        )
        layer.run(T)
        rates[trial] = [neuron["firing_rate_hz"] for neuron in layer.summary()["stats"]]
    return rates


def nearest_centroid(
    sample: NDArray[np.float64],
    centroids: NDArray[np.float64] | Sequence[NDArray[np.float64]],
) -> int:
    """Return the class whose mean rate vector is nearest to the sample.

    Parameters
    ----------
    sample : NDArray[np.float64]
        Firing rates of one presentation.
    centroids : NDArray[np.float64] | Sequence[NDArray[np.float64]]
        Mean rate vector of each class, one per row.

    Returns
    -------
    int
        Row of the nearest vector, the lower one if two are equally near.
    """
    return int(np.argmin(np.linalg.norm(np.asarray(centroids) - sample, axis=1)))


@dataclass(frozen=True)
class PatternClassification:
    """Outcome of one classification run.

    Attributes
    ----------
    centroids : NDArray[np.float64]
        Mean training rates, one row per class.
    labels : NDArray[np.int64]
        True class of each test presentation.
    predictions : NDArray[np.int64]
        Class given to each test presentation.
    """

    centroids: NDArray[np.float64]
    labels: NDArray[np.int64]
    predictions: NDArray[np.int64]

    @property
    def accuracy(self) -> float:
        """Share of test presentations with the right class."""
        return float(np.mean(self.predictions == self.labels))

    @property
    def confusion(self) -> NDArray[np.int64]:
        """Test presentations by true class (row) and given class (column)."""
        size = len(self.centroids)
        matrix = np.zeros((size, size), dtype=np.int64)
        np.add.at(matrix, (self.labels, self.predictions), 1)
        return matrix


def classify_patterns(
    patterns: Sequence[Sequence[float]],
    weight_values: Sequence[float],
    *,
    n_train: int,
    n_test: int,
    n_neurons: int = 5,
    T: int = 2500,
    noise_std: float = 0.03,
    length: int = 4096,
) -> PatternClassification:
    """Learn one mean rate vector per pattern and classify new presentations.

    Parameters
    ----------
    patterns : Sequence[Sequence[float]]
        Channel inputs of each class.
    weight_values : Sequence[float]
        Weight of each channel, the same for all neurons.
    n_train : int
        Training presentations per class.
    n_test : int
        Test presentations per class, with streams the training did not use.
    n_neurons : int, default=5
        Neurons in the layer.
    T : int, default=2500
        Steps of one millisecond per presentation.
    noise_std : float, default=0.03
        Standard deviation of the membrane noise.
    length : int, default=4096
        Bits per stream.

    Returns
    -------
    PatternClassification
        Centroids, true classes and given classes.
    """

    def rates(label: int, trials: int, seed: int) -> NDArray[np.float64]:
        return run_pattern_trials(
            label, patterns[label], weight_values, n_neurons, T, trials, seed, noise_std, length
        )

    classes = range(len(patterns))
    centroids = np.stack([rates(label, n_train, TRAIN_SEED).mean(axis=0) for label in classes])
    samples = np.vstack([rates(label, n_test, TEST_SEED) for label in classes])
    return PatternClassification(
        centroids=centroids,
        labels=np.repeat(np.arange(len(patterns), dtype=np.int64), n_test),
        predictions=np.array([nearest_centroid(row, centroids) for row in samples], dtype=np.int64),
    )
