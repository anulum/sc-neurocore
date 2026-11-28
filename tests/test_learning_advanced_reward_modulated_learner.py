# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestRewardModulatedLearner from former test_learning_advanced.py

"""Focused suite: TestRewardModulatedLearner from former test_learning_advanced.py."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from sc_neurocore.learning.advanced import (
    RewardModulatedLearner,
)
from sc_neurocore.network.projection import Projection
from tests.learning_advanced_support import (
    _make_small_network,
)


class TestRewardModulatedLearner:
    """Reward-modulated STDP."""

    def test_coincident_activity_potentiates_and_depresses_with_reward_sign(self) -> None:
        """Positive reward potentiates coincident synapses; negative reward depresses >= 0."""
        net, proj = _make_small_network()
        proj.data[:] = 0.5
        rstdp = RewardModulatedLearner(net, tau_reward=100.0)
        proj.source.voltages[:] = 1.0
        proj.target.voltages[:] = 1.0

        w_before = proj.data.copy()
        rstdp.step(reward=10.0)
        assert np.all(proj.data > w_before)
        np.testing.assert_allclose(proj.data, w_before + 0.1)

        # Negative reward drives weights down and clamps at zero.
        rstdp.step(reward=-1000.0)
        assert np.all(proj.data == 0.0)

    def test_zero_reward_minimal_change(self) -> None:
        """Zero reward leaves the weights unchanged."""
        net, proj = _make_small_network()
        rstdp = RewardModulatedLearner(net, tau_reward=100.0)
        w_before = proj.data.copy()
        net.run(duration=0.01, dt=0.001)
        rstdp.step(reward=0.0)
        dw = proj.data - w_before
        np.testing.assert_allclose(dw, 0.0, atol=1e-10)

    def test_rejects_invalid_tau_reward_and_handles_late_projection(self) -> None:
        """Non-positive tau_reward, non-finite reward fail closed; late projections initialise."""
        net, proj = _make_small_network()
        with pytest.raises(ValueError, match="tau_reward"):
            RewardModulatedLearner(net, tau_reward=0.0)

        rstdp = RewardModulatedLearner(net, tau_reward=50.0)
        with pytest.raises(ValueError, match="reward"):
            rstdp.step(reward=float("nan"))
        with pytest.raises(TypeError, match="reward"):
            rstdp.step(reward=cast(Any, True))

        late_proj = Projection(proj.source, proj.target, weight=0.2)
        net.projections.append(late_proj)
        proj.source.voltages[:] = 1.0
        proj.target.voltages[:] = 1.0
        rstdp.step(reward=1.0)
        assert np.all(late_proj.data > 0.2)
