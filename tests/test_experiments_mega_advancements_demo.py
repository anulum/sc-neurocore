# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Component demonstration

"""The six components give what their definitions give."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.mega_advancements_demo import (
    recalled_name,
    rewarded_weight,
    run_demo,
)


@pytest.mark.parametrize("reward", [1.0, 10.0, -10.0])
def test_the_weight_changes_by_the_rewarded_trace(reward: float) -> None:
    """One coincidence leaves a trace of 0.9, and the learning rate is 0.01."""
    assert rewarded_weight(reward) == pytest.approx(0.5 + 0.01 * reward * 0.9)


def test_the_memory_finds_the_nearest_vector() -> None:
    """With a third of the bits wrong it is still nearer than a random vector."""
    assert [recalled_name(damage) for damage in (0.0, 0.1, 0.33)] == ["cat"] * 3
    np.random.seed(1)
    assert recalled_name(damage=0.9) == "dog"


def test_the_demonstration_returns_what_it_prints(capsys: pytest.CaptureFixture[str]) -> None:
    """Six numbered lines show the values of the result."""
    np.random.seed(11)
    result = run_demo()

    assert result.reservoir.shape == (5,)
    assert 0.0 < result.reservoir.min() <= result.reservoir.max() <= 0.5 * 1.5
    assert result.flipped == pytest.approx(0.3, abs=0.06)
    assert np.all(result.attended[0] >= result.values.min(axis=0))
    assert np.all(result.attended[0] <= result.values.max(axis=0))
    assert result.verilog.startswith("module my_sc_chip (")
    assert "output wire [9:0] output_bus" in result.verilog
    assert "wire [63:0] layer_0_to_1;" in result.verilog
    assert result.recalled == "cat"
    lines = capsys.readouterr().out.splitlines()
    assert [line[:4] for line in lines] == [f"[{number}] " for number in range(1, 7)]
    assert lines[1] == f"[2] Weight after a reward: 0.5 -> {result.rewarded_weight:.4f}"
    assert lines[2] == f"[3] Flipped bits: {result.flipped:.1%} at an error rate of 30%"
    assert lines[4].endswith(f"{len(result.verilog.splitlines())} lines")
