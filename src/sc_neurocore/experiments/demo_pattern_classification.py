# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Two patterns told apart by rates

"""Tell two input patterns apart by the firing rates of a stochastic layer.

Both patterns have the same three intensities in reverse order. The weights are not
symmetric, so the patterns drive the layer differently.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.experiments.pattern_trials import (
    PatternClassification,
    classify_patterns,
    nearest_centroid,
)
from sc_neurocore.experiments.pattern_trials import run_pattern_trials as run_pattern_trials

PATTERNS = ((0.02, 0.05, 0.08), (0.08, 0.05, 0.02))
WEIGHTS = (0.3, 0.6, 0.9)


def nearest_centroid_classify(
    sample: NDArray[np.float64],
    centroid_A: NDArray[np.float64],
    centroid_B: NDArray[np.float64],
) -> int:
    """Return which of two mean rate vectors is nearer to the sample.

    Parameters
    ----------
    sample : NDArray[np.float64]
        Firing rates of one presentation.
    centroid_A : NDArray[np.float64]
        Mean rate vector of the first class.
    centroid_B : NDArray[np.float64]
        Mean rate vector of the second class.

    Returns
    -------
    int
        0 for the first class, also when both are equally near, and 1 for the second.
    """
    return nearest_centroid(sample, np.stack([centroid_A, centroid_B]))


def demo(n_train: int = 10, n_test: int = 10) -> PatternClassification:
    """Classify new presentations of both patterns and print the result.

    Parameters
    ----------
    n_train : int, default=10
        Training presentations per pattern.
    n_test : int, default=10
        Test presentations per pattern.

    Returns
    -------
    PatternClassification
        Centroids, true classes and given classes.
    """
    result = classify_patterns(PATTERNS, WEIGHTS, n_train=n_train, n_test=n_test)
    for label, centroid in enumerate(result.centroids):
        print(f"Mean firing rates of pattern {label} (Hz): {centroid.round(2)}")
    print(f"Test accuracy, nearest mean rate vector: {result.accuracy * 100:.1f}%")
    print("True classes: ", result.labels)
    print("Given classes:", result.predictions)
    return result


if __name__ == "__main__":
    demo()
