# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Demonstration of the parameter sweep

"""Every setting is measured once, and the best one is named."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments import pattern_trials
from sc_neurocore.experiments.demo_param_sweep import (
    SweepPoint,
    demo,
    nearest_centroid_multi,
    run_pattern_trials,
)
from sc_neurocore.experiments.demo_pattern_classification_3class import PATTERNS, WEIGHTS
from sc_neurocore.experiments.pattern_trials import classify_patterns


def test_the_sweep_measures_every_setting(capsys: pytest.CaptureFixture[str]) -> None:
    """The points keep the order of the grids, and one is measured again by hand."""
    points = demo((1, 2), (300, 600), (0.03,), n_train=2, n_test=2)

    assert [(p.n_neurons, p.steps, p.noise_std) for p in points] == [
        (1, 300, 0.03),
        (1, 600, 0.03),
        (2, 300, 0.03),
        (2, 600, 0.03),
    ]
    again = classify_patterns(
        PATTERNS, WEIGHTS, n_train=2, n_test=2, n_neurons=2, T=600, noise_std=0.03, length=600
    )
    assert points[3].accuracy == again.accuracy
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5
    best = max(points, key=lambda point: point.accuracy)
    assert best == SweepPoint(best.n_neurons, best.steps, 0.03, best.accuracy)
    assert lines[4] == (
        f"Best: n_neurons={best.n_neurons}, steps={best.steps}, "
        f"noise_std=0.03, accuracy {best.accuracy * 100:.2f}%"
    )
    assert lines[points.index(best)] == (
        f"n_neurons={best.n_neurons}, steps={best.steps}, noise_std=0.03: "
        f"accuracy {best.accuracy * 100:.2f}%"
    )


def test_one_setting_can_be_presented_alone() -> None:
    """The streams are as long as the presentation, and the noise stands before the trials."""
    rates = run_pattern_trials(1, PATTERNS[1], WEIGHTS, 2, 400, 0.05, 3)
    assert rates.shape == (3, 2)
    np.testing.assert_array_equal(
        rates,
        pattern_trials.run_pattern_trials(
            1, PATTERNS[1], WEIGHTS, n_neurons=2, T=400, n_trials=3, noise_std=0.05, length=400
        ),
    )
    assert [nearest_centroid_multi(row, [row + 9.0, row + 1.0, row - 2.0]) for row in rates] == [
        1
    ] * 3
