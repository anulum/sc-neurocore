# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What a network calls after each of its steps

"""Contract of an object that follows a running network step by step."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .population import Population


@runtime_checkable
class StepObserver(Protocol):
    """An object a network calls once per step, such as a learning rule.

    ``Network.add`` accepts every object that has the method below.
    """

    def observe_step(self, spikes: Mapping[Population, np.ndarray[Any, Any]]) -> None:
        """Take the spikes of one step.

        Parameters
        ----------
        spikes : Mapping[Population, np.ndarray[Any, Any]]
            For every population of the network one 0 or 1 per neuron.
        """
