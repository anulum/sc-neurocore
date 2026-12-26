# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Large systems demonstration

"""The four building blocks give what their definitions give."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.accel.mpi_driver import MPIDriver
from sc_neurocore.experiments.exascale_demo import evolved_output, run_exascale_demo


@pytest.mark.parametrize("target", [0.4, 4.6])
def test_the_search_reaches_a_target_far_from_the_start(target: float) -> None:
    """Five random weights have a sum near 2.5, so luck does not reach these targets."""
    np.random.seed(8)
    assert evolved_output(generations=30, target=target) == pytest.approx(target, abs=0.15)


def test_the_demonstration_returns_what_it_prints(capsys: pytest.CaptureFixture[str]) -> None:
    """Four numbered lines show the values of the result."""
    np.random.seed(9)
    result = run_exascale_demo()

    ranks = MPIDriver().size
    assert result.chunk.tolist() == list(range(-(-10 // ranks)))
    assert result.evolved == pytest.approx(1.0, abs=0.05)
    assert 0.0 < abs(result.twin_voltage - 0.5) < 0.05
    assert result.explanation == "The agent is active on: Apple, Cherry"
    assert capsys.readouterr().out.splitlines() == [
        f"[1] Rank 0 of {ranks} received {len(result.chunk)} of 10 items",
        f"[2] Output of the evolved layer: {result.evolved:.3f} (target 1.0)",
        f"[3] Voltage of the emulated twin: {result.twin_voltage:.4f} (sent 0.5)",
        f"[4] {result.explanation}",
    ]
