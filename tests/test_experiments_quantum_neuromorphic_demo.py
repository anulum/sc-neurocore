# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Network components demonstration

"""The six components give what their definitions give."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.quantum_neuromorphic_demo import adapted_threshold, run_demo


@pytest.mark.parametrize("steps", [1, 50])
def test_the_threshold_rises_by_the_excess_rate(steps: int) -> None:
    """The trace after n spikes is 1 - 0.95^n, and each step adds 0.01 times its excess."""
    excess = sum(1.0 - 0.95**step - 0.5 for step in range(1, steps + 1))
    assert adapted_threshold(steps) == pytest.approx(1.0 + 0.01 * excess)


def test_the_demonstration_returns_what_it_prints(capsys: pytest.CaptureFixture[str]) -> None:
    """Every result has its value from the definition, and the lines show it."""
    np.random.seed(6)
    result = run_demo()

    assert result.spins.tolist() in ([0, 0, 0], [1, 1, 1])
    assert result.energy == -2.0
    expected = np.zeros((10, 10))
    # The events come at 10, 11 and 12 ms, and the camera forgets with 100 ms.
    expected[5:8, 5] = np.tanh(np.exp([-0.02, -0.01, 0.0]))
    np.testing.assert_allclose(result.activity, expected, rtol=1e-6)
    assert result.frame.shape == (10, 10, 10)
    assert not result.frame[expected == 0.0].any()
    assert result.majority.tolist() == [1, 1, 0, 0, 1]
    assert result.connections.sum() == 10 * 4
    assert not np.diagonal(result.connections).any()
    assert result.threshold == adapted_threshold()
    assert 0 <= result.digit <= 9
    lines = capsys.readouterr().out.splitlines()
    assert [line[:4] for line in lines] == [f"[{number}] " for number in range(1, 7)]
    assert f"energy {result.energy:.1f} " in lines[0]
    assert lines[1] == "[2] Event camera: 3 active pixels, streams (10, 10, 10)"
    assert lines[4].endswith(f"-> {result.threshold:.4f}")
