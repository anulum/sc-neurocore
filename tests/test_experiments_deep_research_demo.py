# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Research components demonstration

"""The six components give what their formulas give."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore.experiments.deep_research_demo import (
    faulty_layer,
    heat_profile,
    run_deep_research_demo,
)


@pytest.mark.parametrize("time", [2.0, 10.0])
def test_the_heat_follows_the_exact_solution(time: float) -> None:
    """Each cell holds the integral of a normal distribution with variance 0.2 * time."""
    width = math.sqrt(2.0 * 0.2 * time)
    edges = [math.erf((edge - 10.0) / width) / 2.0 for edge in range(21)]
    np.testing.assert_allclose(heat_profile(time, walkers=40_000), np.diff(edges), atol=0.01)


def test_a_layer_of_stuck_devices_keeps_no_weight() -> None:
    """With every device stuck only 0 and 1 are left, with none stuck small errors."""
    np.random.seed(4)
    ideal, stuck = faulty_layer(stuck_rate=1.0)
    assert set(stuck.ravel().tolist()) == {0.0, 1.0}
    same, written = faulty_layer(stuck_rate=0.0)
    np.testing.assert_array_equal(same, ideal)
    assert 0.02 < np.abs(written - ideal).mean() < 0.06


def test_the_demonstration_returns_what_it_prints(capsys: pytest.CaptureFixture[str]) -> None:
    """Six numbered lines show the values of the result."""
    np.random.seed(2)
    result = run_deep_research_demo()

    assert result.truth_table == {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}
    assert result.transformed.shape == result.token.shape == (8,)
    assert result.transformed.min() >= 0.0
    assert result.transformed.max() <= 1.0
    assert result.chaotic_bits.shape == (20,)
    assert result.temperature.sum() == pytest.approx(1.0)
    assert result.graph_features.shape == (2, 4)
    lines = capsys.readouterr().out.splitlines()
    assert [line[:4] for line in lines] == [f"[{number}] " for number in range(1, 7)]
    assert lines[1] == f"[2] Chaotic bits: {result.chaotic_bits}"
    assert lines[2] == "[3] Dendritic XOR: 0,0 -> 0, 0,1 -> 1, 1,0 -> 1, 1,1 -> 0"
    middle = " ".join(f"{value:.3f}" for value in result.temperature[8:12])
    assert lines[3].endswith(f"[{middle}]")
    change = np.abs(result.faulty_weights - result.ideal_weights).mean()
    assert lines[4].endswith(f" {change:.3f}")
