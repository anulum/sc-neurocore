# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Demonstration with two patterns

"""The reversed pattern is told apart, and the output says how well."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.demo_pattern_classification import (
    PATTERNS,
    WEIGHTS,
    demo,
    nearest_centroid_classify,
)


def test_both_patterns_are_recognised(capsys: pytest.CaptureFixture[str]) -> None:
    """The first pattern has half as much more current and by far the higher rates."""
    drive = [sum(x * w for x, w in zip(p, WEIGHTS, strict=True)) for p in PATTERNS]
    assert drive[0] == pytest.approx(1.5 * drive[1])

    result = demo(n_train=3, n_test=4)

    assert result.accuracy == 1.0
    assert result.centroids[0].min() > 5 * result.centroids[1].max()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"Mean firing rates of pattern 0 (Hz): {result.centroids[0].round(2)}"
    assert lines[2:] == [
        "Test accuracy, nearest mean rate vector: 100.0%",
        "True classes:  [0 0 0 0 1 1 1 1]",
        "Given classes: [0 0 0 0 1 1 1 1]",
    ]


@pytest.mark.parametrize(("rate", "label"), [(1.0, 0), (5.0, 0), (5.1, 1), (12.0, 1)])
def test_a_sample_belongs_to_the_nearer_of_two_vectors(rate: float, label: int) -> None:
    """Halfway between both the first class wins."""
    sample = np.array([rate, 3.0])
    assert nearest_centroid_classify(sample, np.array([0.0, 3.0]), np.array([10.0, 3.0])) == label
