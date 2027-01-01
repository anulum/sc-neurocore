# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hypervisor tenant domain

"""Define tenant priority, QoS, checkpoint, and runtime state contracts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np


class TenantPriority(Enum):
    """Priority of a tenant; a lower number goes first."""

    REALTIME = 0
    HIGH = 1
    NORMAL = 2
    BEST_EFFORT = 3


@dataclass
class QoSPolicy:
    """Quality-of-Service policy for a tenant."""

    max_bandwidth_mbps: float = 100.0
    max_latency_us: float = 1000.0
    min_compute_share: float = 0.1
    max_neurons: int = 1024
    max_synapses: int = 16384
    preemptible: bool = True


@dataclass
class TenantState:
    """Checkpointable state for live migration.

    Attributes
    ----------
    neuron_voltages : Optional[np.ndarray[Any, Any]], default=None
        Membrane potentials.
    synapse_weights : Optional[np.ndarray[Any, Any]], default=None
        Weights.
    spike_queues : Optional[np.ndarray[Any, Any]], default=None
        Spikes that have not been delivered.
    lfsr_state : int, default=0
        Register of the random source.
    timestep : int, default=0
        Number of the next step.
    checksum : str, default=""
        Fingerprint from the last seal; empty before the first one.
    """

    neuron_voltages: Optional[np.ndarray[Any, Any]] = None
    synapse_weights: Optional[np.ndarray[Any, Any]] = None
    spike_queues: Optional[np.ndarray[Any, Any]] = None
    lfsr_state: int = 0
    timestep: int = 0
    checksum: str = ""

    def fingerprint(self) -> str:
        """Return the fingerprint of the present state without keeping it.

        It covers the type, the shape and the content of each array, and which
        of them are there.

        Returns
        -------
        str
            The first 16 hexadecimal digits of a SHA-256 digest.
        """
        h = hashlib.sha256()
        for array in (self.neuron_voltages, self.synapse_weights, self.spike_queues):
            head = None if array is None else [array.dtype.str, *array.shape]
            h.update(json.dumps(head, allow_nan=False).encode())
            h.update(b"" if array is None else array.tobytes())
        h.update(json.dumps([int(self.lfsr_state), int(self.timestep)], allow_nan=False).encode())
        return h.hexdigest()[:16]

    def compute_checksum(self) -> str:
        """Seal the present state: keep its fingerprint as ``checksum`` and return it."""
        self.checksum = self.fingerprint()
        return self.checksum

    def is_intact(self) -> bool:
        """Tell whether the state was sealed and has not changed since."""
        return self.checksum != "" and self.checksum == self.fingerprint()


@dataclass
class Tenant:
    """One SC network tenant on the hypervisor."""

    tenant_id: str
    name: str
    priority: TenantPriority = TenantPriority.NORMAL
    qos: QoSPolicy = field(default_factory=QoSPolicy)
    region_id: Optional[int] = None
    state: Optional[TenantState] = None
    active: bool = False
    total_spikes: int = 0
    total_cycles: int = 0
    created_ns: int = 0
    last_scheduled_ns: int = 0
