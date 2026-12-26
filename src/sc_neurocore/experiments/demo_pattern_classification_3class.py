# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Three patterns told apart by rates

"""Tell three input patterns apart by the firing rates of a stochastic layer.

The neurons share their weights, so a pattern reaches them as one mean current. The
first pattern has the largest. The second and the third differ by a few per cent
only, and the confusion matrix shows how often the layer mixes them up.
"""

from __future__ import annotations

from sc_neurocore.experiments.pattern_trials import PatternClassification, classify_patterns
from sc_neurocore.experiments.pattern_trials import nearest_centroid as nearest_centroid_multi
from sc_neurocore.experiments.pattern_trials import run_pattern_trials as run_pattern_trials

PATTERNS = ((0.02, 0.05, 0.08), (0.08, 0.05, 0.02), (0.04, 0.09, 0.01))
WEIGHTS = (0.3, 0.6, 0.9)

__all__ = ["PATTERNS", "WEIGHTS", "demo", "nearest_centroid_multi", "run_pattern_trials"]


def demo(n_train: int = 12, n_test: int = 18) -> PatternClassification:
    """Classify new presentations of the patterns and print the confusion matrix.

    Parameters
    ----------
    n_train : int, default=12
        Training presentations per pattern.
    n_test : int, default=18
        Test presentations per pattern.

    Returns
    -------
    PatternClassification
        Centroids, true classes and given classes.
    """
    result = classify_patterns(PATTERNS, WEIGHTS, n_train=n_train, n_test=n_test)
    for label, centroid in enumerate(result.centroids):
        print(f"Mean firing rates of pattern {label} (Hz): {centroid.round(2)}")
    print(f"Test accuracy with three classes: {result.accuracy * 100:.1f}%")
    print("Confusion matrix (rows true, columns given):")
    print(result.confusion)
    return result


if __name__ == "__main__":
    demo()
