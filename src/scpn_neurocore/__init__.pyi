# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public types for the lazy SCPN bridge

"""Re-export the implementation types without loading codecs at runtime."""

from .bridge import (
    QPUBridgeArtifact,
    SourceDataUnavailable,
    load_connectome,
    load_live_stream,
    load_power_grid,
    load_tokamak_data,
    validate_qpu_artifact_payload,
)
from .datastream import (
    SC_NEUROCORE_DATASTREAM_SCHEMA_VERSION,
    DatastreamValidationError,
    SCNeuroCoreDatastreamPacket,
    build_datastream_packet,
    validate_datastream_payload,
)
from .receiver import decode_datastream_payload

__all__ = [
    "SC_NEUROCORE_DATASTREAM_SCHEMA_VERSION",
    "DatastreamValidationError",
    "SCNeuroCoreDatastreamPacket",
    "QPUBridgeArtifact",
    "SourceDataUnavailable",
    "build_datastream_packet",
    "decode_datastream_payload",
    "load_connectome",
    "load_live_stream",
    "load_power_grid",
    "load_tokamak_data",
    "validate_datastream_payload",
    "validate_qpu_artifact_payload",
]
