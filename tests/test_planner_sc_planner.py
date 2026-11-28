# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSCPlanner from former test_planner.py

"""Focused suite: TestSCPlanner from former test_planner.py."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
import pytest
from sc_neurocore.world_model.planner import (
    SCPlanner,
)
from sc_neurocore.world_model.predictive_model import (
    PredictiveWorldModel,
)


class _LinearGoalWorldModel(PredictiveWorldModel):
    """Deterministic linear world model where action shifts state directly toward the goal."""

    def __init__(self) -> None:
        super().__init__(state_dim=2, action_dim=1)

    def predict_next_state(
        self,
        current_state: ArrayLike,
        action: ArrayLike,
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        """Advance state linearly along the proposed scalar action."""
        state_arr = np.asarray(current_state, dtype=np.float64)
        action_arr = np.asarray(action, dtype=np.float64)
        return np.asarray(state_arr + action_arr[0] * np.array([0.8, 0.8]), dtype=np.float64)


class _NonFiniteWorldModel(PredictiveWorldModel):
    """World model returning non-finite predictions to test planner refusal."""

    def __init__(self) -> None:
        super().__init__(state_dim=2, action_dim=1)

    def predict_next_state(
        self,
        current_state: ArrayLike,
        action: ArrayLike,
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        """Return NaN states regardless of action."""
        _ = action
        state_arr = np.asarray(current_state, dtype=np.float64)
        return np.full_like(state_arr, np.nan, dtype=np.float64)


class TestSCPlanner:
    """The stochastic-computing action planner."""

    def test_propose_action_shape(self) -> None:
        """A proposed action has the action dimension."""
        np.random.seed(42)
        m = PredictiveWorldModel(state_dim=3, action_dim=2)
        p = SCPlanner(world_model=m)
        s = np.array([0.5, 0.5, 0.5])
        g = np.array([0.9, 0.1, 0.5])
        action = p.propose_action(s, g, n_candidates=20)
        assert action.shape == (2,)
        assert np.all(np.isfinite(action))
        assert np.all((action >= 0.0) & (action <= 1.0))

    def test_plan_sequence_length(self) -> None:
        """A plan holds one action per requested step."""
        np.random.seed(42)
        m = PredictiveWorldModel(state_dim=3, action_dim=2)
        p = SCPlanner(world_model=m)
        s = np.array([0.5, 0.5, 0.5])
        g = np.array([0.9, 0.1, 0.5])
        plan = p.plan_sequence(s, g, horizon=3)
        assert len(plan) == 3
        assert all(a.shape == (2,) for a in plan)
        assert p.plan_sequence(s, g, horizon=0) == []

    def test_plan_moves_toward_goal(self) -> None:
        """The planner selects the best sampled action that moves strictly toward the goal."""
        np.random.seed(0)
        m = _LinearGoalWorldModel()
        p = SCPlanner(world_model=m)
        s = np.array([0.1, 0.1])
        g = np.array([0.9, 0.9])
        action = p.propose_action(s, g, n_candidates=50)
        ns = m.predict_next_state(s, action)
        d_before = float(np.linalg.norm(s - g))
        d_after = float(np.linalg.norm(ns - g))
        assert action.shape == (1,)
        assert 0.0 <= float(action[0]) <= 1.0
        assert d_after < d_before
        assert d_after < 0.05

    @pytest.mark.parametrize("bad_candidates", [0, -1, True, False])
    def test_propose_action_refuses_invalid_candidate_count(
        self, bad_candidates: int | bool
    ) -> None:
        """Non-positive or boolean candidate counts are refused explicitly."""
        m = PredictiveWorldModel(state_dim=2, action_dim=1)
        p = SCPlanner(world_model=m)
        with pytest.raises(ValueError, match="n_candidates"):
            p.propose_action(np.zeros(2), np.ones(2), n_candidates=bad_candidates)

    @pytest.mark.parametrize("bad_horizon", [-1, True, False])
    def test_plan_sequence_refuses_invalid_horizon(self, bad_horizon: int | bool) -> None:
        """Negative or boolean planning horizons are refused explicitly."""
        m = PredictiveWorldModel(state_dim=2, action_dim=1)
        p = SCPlanner(world_model=m)
        with pytest.raises(ValueError, match="horizon"):
            p.plan_sequence(np.zeros(2), np.ones(2), horizon=bad_horizon)

    def test_propose_action_refuses_non_finite_predictions(self) -> None:
        """A world model producing only non-finite predictions raises ValueError."""
        p = SCPlanner(world_model=_NonFiniteWorldModel())
        with pytest.raises(ValueError, match="finite"):
            p.propose_action(np.zeros(2), np.ones(2), n_candidates=4)
