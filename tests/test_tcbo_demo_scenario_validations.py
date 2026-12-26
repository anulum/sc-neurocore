# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Scenarios of the TCBO demonstration

"""The gate does in each scenario what the description says, for several seeds."""

from __future__ import annotations

import pytest

from sc_neurocore.experiments.demo_tcbo_consciousness import run_demo
from sc_neurocore.experiments.tcbo_demo_engine import SCENARIOS, ScenarioName


@pytest.mark.parametrize("seed", [42, 1])
def test_the_gate_follows_the_descriptions(seed: int, capsys: pytest.CaptureFixture[str]) -> None:
    """Two gates stay open, one stays closed, one closes and one opens."""
    outcomes = run_demo(seed, dt=0.01)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Gate open above p_h1 = 0.72"
    assert len(lines) == 1 + 2 * len(outcomes)
    for number, (name, outcome) in enumerate(outcomes.items()):
        assert lines[1 + 2 * number] == f"{name.value}: {SCENARIOS[name].description}"
        assert lines[2 + 2 * number] == (
            f"  p_h1 {outcome.first:.3f} -> {outcome.last:.3f}, open {outcome.open_share:.0%} "
            f"of {SCENARIOS[name].duration_s:.0f} s, coupling factor {outcome.kappa:.2f}"
        )

    assert outcomes[ScenarioName.HEALTHY_AWAKE].open_share == 1.0
    assert outcomes[ScenarioName.MEDITATION].open_share == 1.0
    assert outcomes[ScenarioName.ANESTHESIA].open_share == 0.0
    closing, opening = outcomes[ScenarioName.SLEEP_ONSET], outcomes[ScenarioName.RECOVERY]
    assert closing.first > 0.72 > closing.last
    assert opening.first < 0.72 < opening.last
    assert (closing.kappa, opening.kappa) == (2.5, 5.0)
