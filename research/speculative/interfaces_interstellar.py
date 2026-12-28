# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Delay-tolerant interstellar network

"""A network node that stores packets until its link is up."""

import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Packet:
    """Hold data on its way.

    Parameters
    ----------
    id : int
        Number of the packet.
    data : np.ndarray
        What it carries.
    ttl : int
        Hops that are left. Nothing here drops a packet whose hops are used up.
    """

    id: int
    data: np.ndarray
    ttl: int = 1000  # Time To Live (Years)


@dataclass
class InterstellarDTN:
    """Store packets and forward them in the order of their arrival.

    Parameters
    ----------
    node_id : str
        Name of the node.
    buffer : list of Packet
        Packets that wait.
    link_availability : float
        Probability that the link is up in a step.
    """

    node_id: str
    buffer: List[Packet] = field(default_factory=list)
    link_availability: float = 0.1  # Probability of link up

    def receive(self, packet: Packet):
        """Add a packet to those that wait.

        Parameters
        ----------
        packet : Packet
            The packet.
        """
        self.buffer.append(packet)
        logger.debug("DTN Node %s: Packet %d buffered.", self.node_id, packet.id)

    def step(self) -> Optional[Packet]:
        """Forward the oldest packet if the link is up.

        Returns
        -------
        Packet or None
            The packet with one hop less, or None when the link is down or no packet waits.
        """
        if not self.buffer:
            return None

        # Check link
        if np.random.random() < self.link_availability:
            # Link UP
            packet = self.buffer.pop(0)  # FIFO
            packet.ttl -= 1  # Cost of hop
            return packet

        return None
