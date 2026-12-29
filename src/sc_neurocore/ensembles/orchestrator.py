# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Multi-agent ensemble orchestration with consensus and

"""Multi-agent ensemble orchestration with consensus and coordinated missions."""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from ..core.orchestrator import CognitiveOrchestrator

logger = logging.getLogger(__name__)


@dataclass
class EnsembleOrchestrator:
    """A group of agents that answer together and share one goal.

    ``agents`` holds the agents by name.
    """

    agents: Dict[str, CognitiveOrchestrator] = field(default_factory=dict)

    def add_agent(self, name: str, agent: CognitiveOrchestrator) -> None:
        """Take an agent into the group; an agent of the same name is replaced.

        Parameters
        ----------
        name : str
            Name of the agent within the group.
        agent : CognitiveOrchestrator
            The agent.
        """
        self.agents[name] = agent

    def run_consensus(self, pipeline: List[str], initial_input: Any) -> np.ndarray[Any, Any]:
        """Run the same pipeline on every agent and average what they answer.

        Parameters
        ----------
        pipeline : List[str]
            Names of the modules, in the order in which each agent runs them.
        initial_input : Any
            Input of the first module.

        Returns
        -------
        np.ndarray[Any, Any]
            Mean probability over the agents, element by element.
        """
        results = []
        for name, agent in self.agents.items():
            out = agent.execute_pipeline(pipeline, initial_input)
            results.append(out.to_prob())

        ensemble_output: np.ndarray[Any, Any] = np.mean(np.asarray(results), axis=0)
        return ensemble_output

    def coordinated_mission(self, goal: str) -> None:
        """Give every agent the same sub-task of one goal, in place of its former goals.

        Parameters
        ----------
        goal : str
            Name of the goal; the sub-task is this name with ``_subtask`` behind it.
        """
        logger.info("Ensemble: Initiating mission '%s'...", goal)
        for name, agent in self.agents.items():
            logger.info("  Agent '%s': Assigned sub-task.", name)
            agent.active_goals = [f"{goal}_subtask"]
