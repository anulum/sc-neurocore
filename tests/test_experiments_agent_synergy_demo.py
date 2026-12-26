# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Control loop demonstration

"""The commands follow from the signal by the formula of the layer."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.agent_synergy_demo import run_agent_demo
from sc_neurocore.interfaces.real_world import LSLBridge


def test_the_commands_follow_the_signal(capsys: pytest.CaptureFixture[str]) -> None:
    """Scale each channel to a probability p and take cos^2(pi p / 2)."""
    np.random.seed(7)
    commands = run_agent_demo(steps=1)

    np.random.seed(7)
    means = LSLBridge().receive_chunk(max_samples=100).mean(axis=1)
    probability = (means - means.min()) / (means.max() - means.min())
    outputs = np.cos(np.pi * probability / 2.0) ** 2
    expected = [outputs[:4].mean(), outputs[4:].mean()]
    assert abs(expected[0] - expected[1]) > 0.1
    np.testing.assert_allclose(commands, [expected], atol=0.05)
    line = f"Step 0: linear {commands[0, 0]:.3f}, angular {commands[0, 1]:.3f}\n"
    assert capsys.readouterr().out == line


def test_every_step_has_its_own_signal() -> None:
    """Each pass gives a new command between 0 and 1."""
    commands = run_agent_demo(steps=6)
    assert commands.shape == (6, 2)
    assert commands.min() >= 0.0
    assert commands.max() <= 1.0
    assert len(np.unique(commands[:, 0])) > 1
