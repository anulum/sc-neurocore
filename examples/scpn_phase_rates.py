# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Read paired simulation windows in SCPN Phase Orchestrator

"""Read decoded buffers from the observation example in a separate Phase environment."""

from __future__ import annotations

from hashlib import sha256
from importlib import import_module
import json
import sys


def rates(packet: dict[str, object], waveform: str, raster: str) -> dict[str, object]:
    """Return the Phase reader's sample identities and per-layer rates."""
    phase = import_module("scpn_phase_orchestrator.adapters.neurocore_decoded")
    capture = phase.read_decoded_capture(
        json.dumps(packet, allow_nan=False).encode(), bytes.fromhex(waveform), bytes.fromhex(raster)
    )
    return {
        "capture_id": capture.capture_id,
        "start_ns": capture.start_ns,
        "stop_ns_exclusive": capture.stop_ns,
        "channels": capture.channels,
        "layer_of_channel": capture.layer_of_channel,
        "waveform_sha256": sha256(capture.waveform.astype("<i2").tobytes()).hexdigest(),
        "raster_sha256": sha256(capture.raster.tobytes()).hexdigest(),
        "spike_counts": capture.spike_counts,
        "rates_hz": capture.rates_hz_float,
    }


if __name__ == "__main__":
    windows = json.load(sys.stdin)
    json.dump({key: rates(*parts) for key, parts in windows.items()}, sys.stdout, allow_nan=False)
