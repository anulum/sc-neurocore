# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Breadth-first search over binary choices as Everett branches

"""The search through all series of two choices, told as branches of many worlds."""

from dataclasses import dataclass
from typing import List, Optional, Callable


@dataclass
class EverettNode:
    """Hold a state and the choices that led to it.

    Parameters
    ----------
    state_val : int
        The state.
    history : list of int
        Choices, each 0 or 1, in the order in which they were made.
    """

    state_val: int
    history: List[int]


@dataclass
class EverettTreeLayer:
    """Search a tree in which each state branches in two.

    Parameters
    ----------
    max_depth : int
        Number of levels that are searched. The start is the first one.
    """

    max_depth: int = 10

    def solve(
        self,
        start_val: int,
        goal_func: Callable[[int], bool],
        transition_func: Callable[[int, int], int],
    ) -> Optional[List[int]]:
        """Find a shortest series of choices that reaches a goal.

        Parameters
        ----------
        start_val : int
            State at the start.
        goal_func : callable
            Tells of a state whether it is the goal.
        transition_func : callable
            Takes a state and a choice, 0 or 1, and returns the next state.

        Returns
        -------
        list of int or None
            The choices, or None when no state on the searched levels is a goal.
        """
        frontier = [EverettNode(start_val, [])]

        for _ in range(self.max_depth):
            new_frontier = []
            for node in frontier:
                if goal_func(node.state_val):
                    return node.history

                # Branch 0
                s0 = transition_func(node.state_val, 0)
                new_frontier.append(EverettNode(s0, node.history + [0]))

                # Branch 1
                s1 = transition_func(node.state_val, 1)
                new_frontier.append(EverettNode(s1, node.history + [1]))

            frontier = new_frontier
            if not frontier:
                break

        return None
