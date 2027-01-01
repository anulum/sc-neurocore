# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hardware Deployment Package

"""Package a mapped network for deployment to neuromorphic hardware.

Generates a self-contained ``DeploymentPackage`` with configuration
blobs, placement tables, and validation metadata.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .device import DeviceSpec
from .mapping import NeuronPlacement, input_axons

#: Width of the signed weight code in each synapse entry of the configuration blob.
SYNAPSE_WEIGHT_FIELD_BITS = 16
#: Unsigned widths of the placement entry's fields: neuron id, core id, local id.
PLACEMENT_FIELD_BITS = {"neuron_id": 32, "core_id": 16, "local_id": 16}


@dataclass
class DeploymentPackage:
    """Self-contained deployment artifact for neuromorphic hardware.

    Attributes
    ----------
    device : DeviceSpec
        Target device specification.
    placements : list[NeuronPlacement]
        Each neuron needs a distinct pair of core and local slot numbers.
    config_blob : bytes
        Binary configuration data for the target.
    metadata : dict[str, Any], default=field(default_factory=dict)
        Additional deployment metadata. ``weight_scale`` turns the blob's integer weight codes back into weights:
        weight = code / weight_scale.
    """

    device: DeviceSpec
    placements: list[NeuronPlacement]
    config_blob: bytes
    metadata: dict[str, Any] = field(default_factory=dict)


class Deployer:
    """Create and validate deployment packages."""

    def package(
        self,
        adjacency: np.ndarray[Any, Any],
        device: DeviceSpec,
        placements: list[NeuronPlacement],
        weights: np.ndarray[Any, Any] | None = None,
    ) -> DeploymentPackage:
        """Create a deployment package.

        Parameters
        ----------
        adjacency : np.ndarray[Any, Any]
            Network connectivity matrix of shape (N, N).
        device : DeviceSpec
            Target device.
        placements : list[NeuronPlacement]
            Neuron-to-core mapping. An empty list uses no core.
        weights : np.ndarray[Any, Any] | None, default=None
            Weight matrix. When omitted, the adjacency supplies the weights.

        Returns
        -------
        DeploymentPackage
            Package with the weight scale in its metadata. Call ``validate`` to check
            the placements against the device before deployment.

        Raises
        ------
        ValueError
            If explicit weights differ in shape from the adjacency, the device's weight precision is below 1 bit
            or above the blob's 16-bit weight field, a weight is not finite, or a placement id is negative or too
            wide for its field (32-bit neuron id, 16-bit core and local ids).
        """
        if weights is not None and weights.shape != adjacency.shape:
            raise ValueError(
                f"weights of shape {weights.shape} do not match the adjacency's shape {adjacency.shape}"
            )
        w = weights if weights is not None else adjacency
        config, weight_scale = self._build_config(w, placements, device)
        n_neurons = adjacency.shape[0]
        n_synapses = int(np.count_nonzero(w))
        n_cores = max((p.core_id for p in placements), default=-1) + 1

        inside = [p for p in placements if p.neuron_id < n_neurons]
        most_axons = max(input_axons(w, inside).values(), default=0)

        metadata = {
            "n_neurons": n_neurons,
            "n_synapses": n_synapses,
            "n_cores_used": n_cores,
            "max_axons_used": most_axons,
            "device_family": device.family.name,
            "weight_bits": device.weight_bits,
            "weight_scale": weight_scale,
            "fits": n_cores <= device.cores and most_axons <= device.axons_per_core,
        }

        return DeploymentPackage(
            device=device,
            placements=placements,
            config_blob=config,
            metadata=metadata,
        )

    def validate(self, package: DeploymentPackage) -> bool:
        """Validate a deployment package for consistency.

        Parameters
        ----------
        package : DeploymentPackage
            Deployment with a configuration blob and a placement table.

        Returns
        -------
        bool
            True if the blob is non-empty, neuron IDs are unique and non-negative,
            and each ``(core_id, local_id)`` pair is unique and within device limits.
            When supplied, ``n_neurons`` also requires the IDs to cover the range
            from zero to ``n_neurons - 1``, and ``max_axons_used`` must not exceed the
            input axons of a core.
        """
        if not package.config_blob:
            return False

        neuron_ids = [p.neuron_id for p in package.placements]
        if len(set(neuron_ids)) != len(neuron_ids):
            return False  # duplicate neuron placement
        n_neurons = package.metadata.get("n_neurons")
        if n_neurons is not None:
            if not isinstance(n_neurons, int) or isinstance(n_neurons, bool):
                return False  # a neuron count that is not a whole number
            if sorted(neuron_ids) != list(range(n_neurons)):
                return False  # a neuron unplaced, or an id outside the network

        if package.metadata.get("max_axons_used", 0) > package.device.axons_per_core:
            return False  # more sources reach one core than it has input axons

        return self._slots_are_distinct(package)

    @staticmethod
    def _slots_are_distinct(package: DeploymentPackage) -> bool:
        """Return whether each neuron has a slot of the device to itself."""
        occupied: set[tuple[int, int]] = set()
        for p in package.placements:
            if p.neuron_id < 0:
                return False
            if not (
                0 <= p.core_id < package.device.cores
                and 0 <= p.local_id < package.device.neurons_per_core
            ):
                return False
            slot = (p.core_id, p.local_id)
            if slot in occupied:
                return False
            occupied.add(slot)

        return True

    def summary(self, package: DeploymentPackage) -> str:
        """Human-readable deployment summary."""
        m = package.metadata
        lines = [
            "=== Deployment Summary ===",
            f"Device:      {m.get('device_family', 'unknown')}",
            f"Neurons:     {m.get('n_neurons', 0)}",
            f"Synapses:    {m.get('n_synapses', 0)}",
            f"Cores used:  {m.get('n_cores_used', 0)} / {package.device.cores}",
            f"Axons used:  {m.get('max_axons_used', 0)} / {package.device.axons_per_core}",
            f"Fits:        {'Yes' if m.get('fits') else 'No'}",
            f"Config size: {len(package.config_blob)} bytes",
            f"Weight bits: {m.get('weight_bits', 0)}",
        ]
        return "\n".join(lines)

    def _build_config(
        self,
        weights: np.ndarray[Any, Any],
        placements: list[NeuronPlacement],
        device: DeviceSpec,
    ) -> tuple[bytes, float]:
        """Build binary configuration blob and return it with its weight scale.

        Format: header + per-core neuron count + per-synapse (src, tgt, weight code), each code a signed 16-bit
        integer, ``round(weight * scale)``. With ``b >= 2`` bits the codes span ``2**(b-1) - 1`` levels a side and
        ``scale = (2**(b-1) - 1) / max|w|``. One bit codes only the sign: ``+1`` or ``-1``, with ``scale`` the
        inverse of the mean non-zero magnitude, the level that minimises the squared error for a fixed sign pattern.
        """
        bits = device.weight_bits
        if not 1 <= bits <= SYNAPSE_WEIGHT_FIELD_BITS:
            raise ValueError(
                f"weight_bits={bits} does not fit the blob's signed {SYNAPSE_WEIGHT_FIELD_BITS}-bit weight field; "
                f"it must lie in [1, {SYNAPSE_WEIGHT_FIELD_BITS}]"
            )
        if not np.all(np.isfinite(weights)):
            raise ValueError("weights must be finite to be coded (NaN or infinity found)")
        for p in placements:
            for name, width in PLACEMENT_FIELD_BITS.items():
                value = getattr(p, name)
                if not 0 <= value < 2**width:
                    raise ValueError(
                        f"placement {name}={value} does not fit the blob's unsigned {width}-bit field"
                    )
        n = weights.shape[0]
        rows, cols = np.nonzero(weights)
        values = np.asarray(weights[rows, cols], dtype=float)
        magnitudes = np.abs(values)
        if bits == 1:
            level = float(magnitudes.mean()) if values.size else 0.0
            scale = 1.0 / level if level > 0 else 1.0
            codes = np.where(values >= 0, 1, -1)
        else:
            w_max = 2 ** (bits - 1) - 1
            abs_max = float(magnitudes.max()) if values.size else 0.0
            scale = w_max / abs_max if abs_max > 0 else 1.0
            codes = np.clip(np.round(values * scale), -w_max, w_max).astype(int)

        # Header: magic + n_neurons + n_synapses
        buf = bytearray()
        buf.extend(struct.pack(">4sII", b"SCNC", n, int(np.count_nonzero(weights))))

        # Placement table
        for p in placements:
            buf.extend(struct.pack(">IHH", p.neuron_id, p.core_id, p.local_id))

        # Synapse table
        for r, c, code in zip(rows, cols, codes):
            buf.extend(struct.pack(">IIh", int(r), int(c), int(code)))

        return bytes(buf), scale
