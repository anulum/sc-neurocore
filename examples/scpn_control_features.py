# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCPN Control side of the offline observation example

"""Read verified example windows from NeuroCore in the Control interpreter."""

from __future__ import annotations

from importlib import import_module
import json
import sys


def features(
    start: int, stop: int, events: list[tuple[int, int]], channels: int
) -> dict[str, float]:
    """Convert half-open nanosecond bounds to an inclusive Control observation."""
    api = import_module("scpn_control.scpn.observation")
    buffer = api.SpikeBuffer(capacity=max(1, len(events)))
    for time_ns, channel in events:
        buffer.push(api.SpikeEvent(neuron_id=channel, timestamp_ns=time_ns))
    observation = api.AERControlObservation(
        timestamp_ns=stop - 1,
        spike_stream=buffer,
        decode_window_ns=stop - start - 1,
        n_features=channels,
        require_monotonic=True,
    )
    mapping = observation.to_feature_mapping()
    if len(buffer):
        raise ValueError("Control left events in the observation buffer")
    return dict(mapping)


if __name__ == "__main__":
    windows = json.load(sys.stdin)
    json.dump(
        {key: features(*values) for key, values in windows.items()}, sys.stdout, allow_nan=False
    )
