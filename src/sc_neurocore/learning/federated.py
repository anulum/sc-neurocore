# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Majority vote and sum of client bitstreams

"""Majority vote and sum of the bitstreams that several clients send.

Both functions read the bitstream of every client. They protect no client's data: neither noise nor
encryption nor secret sharing is applied. ``sc_neurocore.federated`` has a mechanism that adds
noise and a count of the privacy it spends.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class FederatedAggregator:
    """Join the gradient bitstreams of several clients.

    The caller sees every bitstream. The class keeps nothing between calls.
    """

    @staticmethod
    def aggregate_gradients(client_gradients: list[np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
        """Aggregate gradient bitstreams from multiple clients by majority vote.

        Parameters
        ----------
        client_gradients : list[np.ndarray[Any, Any]]
            Per-client bitstream arrays; all must share the same shape.

        Returns
        -------
        np.ndarray[Any, Any]
            One where more than half of the clients sent a one, as ``uint8``. A tie gives zero.

        Raises
        ------
        ValueError
            If no client is given or the shapes differ.
        """
        if not client_gradients:
            raise ValueError("No gradients to aggregate")

        # Stack: (Num_Clients, Gradient_Size)
        stack = np.stack(client_gradients, axis=0)

        # Sum bits at each position across clients
        # (Client1_bit_i + Client2_bit_i + ... )
        sums = np.sum(stack, axis=0)

        # Majority Vote
        # If sum > num_clients / 2, output 1
        threshold = len(client_gradients) / 2.0

        aggregated: np.ndarray[Any, Any] = (sums > threshold).astype(np.uint8)

        return aggregated

    @staticmethod
    def secure_sum_protocol(client_gradients: list[np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
        """Add the bitstreams of all clients place by place.

        The result is the number that a protocol for secure aggregation would reveal. This function
        is not such a protocol: it receives the bitstreams in the clear.

        Parameters
        ----------
        client_gradients : list[np.ndarray[Any, Any]]
            Per-client bitstream arrays; all must share the same shape.

        Returns
        -------
        np.ndarray[Any, Any]
            How many clients sent a one at each place.

        Raises
        ------
        ValueError
            If no client is given or the shapes differ.
        """
        # In SC, 'Summing' bitstreams usually produces an integer result (0..N).
        # This is strictly not a bitstream anymore but a discretized value.
        stack = np.stack(client_gradients, axis=0)
        summed: np.ndarray[Any, Any] = np.sum(stack, axis=0)
        return summed
