# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Manages Progressive Precision / Early Exit for SC

"""Stop a stochastic computation early when its estimate has settled."""

from dataclasses import dataclass
from typing import Callable, List


@dataclass
class AdaptiveInference:
    """Manages Progressive Precision / Early Exit for SC."""

    check_interval: int = 64
    tolerance: float = 0.05  # 5% stability
    min_length: int = 128
    max_length: int = 2048

    def run_adaptive(self, step_func: Callable[[], float]) -> float:
        """Call ``step_func`` until its estimate has settled or ``max_length`` is reached.

        From ``min_length`` on, the estimate is looked at every ``check_interval`` steps. It has
        settled when the last three of these values lie closer together than ``tolerance``.

        Parameters
        ----------
        step_func : Callable[[], float]
            Runs one step and returns the present estimate.

        Returns
        -------
        float
            The last estimate.
        """
        history: List[float] = []

        current_val = 0.0

        for t in range(self.max_length):
            current_val = step_func()

            if t >= self.min_length and t % self.check_interval == 0:
                # Check stability over last 3 checks
                history.append(current_val)
                if len(history) >= 3:
                    # If variance is low, exit
                    recent = history[-3:]
                    if (max(recent) - min(recent)) < self.tolerance:
                        return current_val

        return current_val
