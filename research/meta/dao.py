# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Agent voting on proposals

"""Proposals and the votes of an agent on them, weighted by its credits."""

import logging
from dataclasses import dataclass, field
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class Proposal:
    """Hold a proposal and the votes on it.

    Parameters
    ----------
    id : int
        Position of the proposal in the ledger.
    action : str
        What is proposed.
    proposer_id : str
        Agent that made the proposal.
    votes_for, votes_against : float
        Sums of the weights on each side.
    status : str
        "Active" until the count, then "Passed", "Rejected" or "Failed".
    """

    id: int
    action: str
    proposer_id: str
    votes_for: float = 0.0
    votes_against: float = 0.0
    status: str = "Active"


@dataclass
class AgentDAO:
    """Keep a ledger of proposals and vote with the credits of one agent.

    Parameters
    ----------
    agent_id : str
        Name of the agent.
    compute_credits : float
        Weight of each of its votes.
    ledger : list of Proposal
        Proposals in the order in which they were made.
    """

    agent_id: str
    compute_credits: float = 10.0
    ledger: List[Proposal] = field(default_factory=list)

    def create_proposal(self, action: str) -> int:
        """Add a proposal to the ledger.

        Parameters
        ----------
        action : str
            What is proposed.

        Returns
        -------
        int
            Number of the proposal.
        """
        pid = len(self.ledger)
        prop = Proposal(pid, action, self.agent_id)
        self.ledger.append(prop)
        logger.info("DAO: Proposal %d created by %s: '%s'", pid, self.agent_id, action)
        return pid

    def vote(self, proposal_id: int, approve: bool):
        """Add the credits of the agent to one side of an active proposal.

        A number beyond the ledger and a counted proposal are ignored.

        Parameters
        ----------
        proposal_id : int
            Number of the proposal.
        approve : bool
            Whether the vote is in favour.
        """
        if proposal_id >= len(self.ledger):
            return

        prop = self.ledger[proposal_id]
        if prop.status != "Active":
            return

        weight = self.compute_credits
        if approve:
            prop.votes_for += weight
        else:
            prop.votes_against += weight

        logger.info(
            "DAO: %s voted %s on #%d (Weight: %s)",
            self.agent_id,
            "YES" if approve else "NO",
            proposal_id,
            weight,
        )

    def finalize_proposal(self, proposal_id: int) -> bool:
        """Count the votes and close the proposal.

        Parameters
        ----------
        proposal_id : int
            Number of a proposal in the ledger.

        Returns
        -------
        bool
            True when the votes in favour outweigh those against. A tie is rejected, and a proposal
            without votes fails.
        """
        prop = self.ledger[proposal_id]
        total_votes = prop.votes_for + prop.votes_against

        if total_votes == 0:
            prop.status = "Failed"
            return False

        if prop.votes_for > prop.votes_against:
            prop.status = "Passed"
            logger.info("DAO: Proposal #%d PASSED.", proposal_id)
            return True
        else:
            prop.status = "Rejected"
            logger.info("DAO: Proposal #%d REJECTED.", proposal_id)
            return False
