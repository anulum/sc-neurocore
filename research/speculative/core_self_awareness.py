# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Self-model kept by observing an orchestrator

"""What an agent notes about itself by looking at its orchestrator."""

import logging
from dataclasses import dataclass, field
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class SelfModel:
    """Hold the notes of an agent about itself.

    Parameters
    ----------
    capabilities : list of str
        Names of its modules.
    current_goals : list of str
        Its goals.
    performance_history : list of float
        Room for results; nothing here fills it.
    confidence : float
        Falls with the number of modules, from 1.
    """

    capabilities: List[str] = field(default_factory=list)
    current_goals: List[str] = field(default_factory=list)
    performance_history: List[float] = field(default_factory=list)
    confidence: float = 1.0


@dataclass
class MetaCognitionLoop:
    """Keep a self-model up to date.

    Parameters
    ----------
    self_model : SelfModel
        The notes that are renewed.
    """

    self_model: SelfModel = field(default_factory=SelfModel)

    def observe(self, orchestrator):
        """Note the modules and goals of an orchestrator.

        The confidence becomes ``1 / (1 + 0.1 * modules)``. It measures no performance.

        Parameters
        ----------
        orchestrator : object
            Has a mapping ``modules`` and may have a list ``active_goals``.
        """
        # 1. Update Capabilities
        self.self_model.capabilities = list(orchestrator.modules.keys())

        # 2. Update Goals
        if hasattr(orchestrator, "active_goals"):
            self.self_model.current_goals = orchestrator.active_goals

        # 3. Assess Confidence (Simulated)
        # In a real system, this would analyze prediction error rates.
        # Here we simulate confidence fluctuation based on module count (complexity).
        complexity = len(self.self_model.capabilities)
        self.self_model.confidence = 1.0 / (1.0 + 0.1 * complexity)

        logger.info(
            "Meta-Cognition: I am aware of %d modules. Confidence: %.2f",
            complexity,
            self.self_model.confidence,
        )

    def reflect(self) -> str:
        """Describe the self-model in two sentences.

        Returns
        -------
        str
            Number of modules and the goals.
        """
        return f"I am an agent with {len(self.self_model.capabilities)} capabilities. My primary goal is {self.self_model.current_goals}."
