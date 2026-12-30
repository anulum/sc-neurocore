# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A local signal through the encoder, orchestrator and rotation layer

"""The printed values follow the known input of the offline demonstration."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.agent_synergy_demo import run_agent_demo


def test_the_commands_follow_the_signal(capsys: pytest.CaptureFixture[str]) -> None:
    """For the ramp, channel k has mean output cos²(π k / 14) before sampling."""
    commands = run_agent_demo(steps=1)
    outputs = np.cos(np.arange(8) * np.pi / 14) ** 2
    expected = [outputs[:4].mean(), outputs[4:].mean()]
    np.testing.assert_allclose(commands, [expected], atol=0.05)
    line = f"Step 0: linear {commands[0, 0]:.3f}, angular {commands[0, 1]:.3f}\n"
    assert capsys.readouterr().out == line


def test_each_step_rotates_the_signal_and_a_new_run_repeats_it() -> None:
    """Four steps swap the two channel groups, eight bring the input back."""
    commands = run_agent_demo(steps=9)
    assert commands.shape == (9, 2)
    assert commands.min() >= 0.0
    assert commands.max() <= 1.0
    np.testing.assert_allclose(commands[4], commands[0, ::-1], atol=0.05)
    np.testing.assert_allclose(commands[8], commands[0], atol=0.05)
    np.testing.assert_array_equal(commands, run_agent_demo(steps=9))
