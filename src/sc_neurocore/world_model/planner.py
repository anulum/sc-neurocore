# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A planner that uses a PredictiveWorldModel to select actions

"""Stochastic-computing action planner driven by a predictive world model."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .predictive_model import PredictiveWorldModel


@dataclass
class SCPlanner:
    """Action planner that evaluates candidate actions through a predictive world model."""

    world_model: PredictiveWorldModel

    def propose_action(
        self,
        current_state: np.ndarray[Any, Any],
        goal_state: np.ndarray[Any, Any],
        n_candidates: int = 10,
    ) -> np.ndarray[Any, Any]:
        """Propose the lowest-distance action among sampled candidates.

        Parameters
        ----------
        current_state : np.ndarray[Any, Any]
            Current state vector.
        goal_state : np.ndarray[Any, Any]
            Target goal state vector.
        n_candidates : int, default=10
            Number of candidate action vectors to sample and evaluate. Must be a
            positive integer.

        Returns
        -------
        np.ndarray[Any, Any]
            Candidate action whose predicted next state is closest to ``goal_state``.

        Raises
        ------
        ValueError
            If ``n_candidates`` is not a positive integer or no candidate yields a
            finite distance to ``goal_state``.
        """
        if type(n_candidates) is not int or n_candidates <= 0:
            raise ValueError("n_candidates must be a positive integer")

        best_action: np.ndarray[Any, Any] | None = None
        min_dist = float("inf")

        for _ in range(n_candidates):
            candidate_action = np.random.uniform(0, 1, self.world_model.action_dim)
            predicted_state = self.world_model.predict_next_state(current_state, candidate_action)
            dist = float(np.linalg.norm(predicted_state - goal_state))
            if math.isfinite(dist) and dist < min_dist:
                min_dist = dist
                best_action = candidate_action

        if best_action is None:
            raise ValueError("world model produced no finite state predictions")
        return best_action

    def plan_sequence(
        self,
        current_state: np.ndarray[Any, Any],
        goal_state: np.ndarray[Any, Any],
        horizon: int = 5,
    ) -> list[np.ndarray[Any, Any]]:
        """Plan a greedy sequence of actions over a fixed horizon.

        Parameters
        ----------
        current_state : np.ndarray[Any, Any]
            Initial state vector.
        goal_state : np.ndarray[Any, Any]
            Target goal state vector.
        horizon : int, default=5
            Number of planning steps to roll out. Must be a non-negative integer.

        Returns
        -------
        list[np.ndarray[Any, Any]]
            Planned action sequence of length ``horizon``.

        Raises
        ------
        ValueError
            If ``horizon`` is not a non-negative integer.
        """
        if type(horizon) is not int or horizon < 0:
            raise ValueError("horizon must be a non-negative integer")

        plan: list[np.ndarray[Any, Any]] = []
        curr_s = current_state
        for _ in range(horizon):
            action = self.propose_action(curr_s, goal_state)
            plan.append(action)
            curr_s = self.world_model.predict_next_state(curr_s, action)
        return plan
