# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Paired receiver checks

"""Check agreement of the two decoded streams with independent metadata."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from typing import Any

import numpy as np
import pytest

import scpn_neurocore
from sc_neurocore.spike_codec import AERSpikeCodec, WaveformCodec
from scpn_neurocore import (
    DatastreamValidationError,
    SCNeuroCoreDatastreamPacket,
    build_datastream_packet,
    decode_datastream_payload,
)


def _capture(
    samples: np.ndarray[Any, Any], raster: np.ndarray[Any, Any], mode: str = "lossless"
) -> tuple[SCNeuroCoreDatastreamPacket, tuple[bytes, bytes]]:
    """Capture the original containers from the public publisher callback."""
    captured: list[tuple[bytes, bytes]] = []
    packet = build_datastream_packet(
        waveform=samples,
        spike_raster=raster,
        source_name="paired",
        source_mode="fixture",
        waveform_codec=WaveformCodec(mode=mode, backend="python"),
        aer_codec=AERSpikeCodec(backend="python"),
        on_encoded=captured.append,
    )
    return packet, captured[0]


@pytest.mark.parametrize("mode", ["full", "waveform", "spike", "lossless", "lossless_rice"])
def test_decode_independent_dense_activity(mode: str) -> None:
    """Decode inverted AER silences separately from waveform spike detections."""
    samples = np.zeros((256, 4), dtype=np.int16)
    activity = np.ones_like(samples, dtype=np.int8)
    activity[-1, 0] = 0
    packet, pair = _capture(samples, activity, mode)
    assert packet.aer_metrics["n_events"] == 1
    payload = json.loads(json.dumps(packet.to_bridge_dict()))
    decoded, restored = decode_datastream_payload(
        payload, encoded_streams=pair, backend="python", max_samples=activity.size
    )
    assert decoded.mode == mode
    np.testing.assert_array_equal(restored, activity)
    if decoded.spike_raster is not None:
        assert not decoded.spike_raster.any()


def test_reject_consistent_hashes_on_unrelated_streams() -> None:
    """Require matching shapes, mode and counts even after updating every digest."""
    samples = np.arange(32, dtype=np.int16).reshape(8, 4)
    activity = np.zeros_like(samples)
    activity[1, 0] = 1
    packet, (wave, aer) = _capture(samples, activity)
    _, (other_wave, other_aer) = _capture(samples.T, activity.T)
    _, (_, inverse) = _capture(samples, 1 - activity)
    _, (_, silence) = _capture(samples, np.zeros_like(activity))
    for blob, message in (
        (other_aer, "spike_shape"),
        (inverse, "n_spikes"),
        (silence, "n_events"),
    ):
        changed = replace(
            packet,
            aer_bytes_sha256=hashlib.sha256(blob).hexdigest(),
            aer_metrics={**packet.aer_metrics, "compressed_bits": len(blob) * 8},
        )
        with pytest.raises(DatastreamValidationError, match=message):
            decode_datastream_payload(changed.to_bridge_dict(), encoded_streams=(wave, blob))
    transposed = replace(
        packet,
        waveform_bytes_sha256=hashlib.sha256(other_wave).hexdigest(),
        waveform_metrics={**packet.waveform_metrics, "compressed_bytes": len(other_wave)},
    )
    with pytest.raises(DatastreamValidationError, match="waveform_shape"):
        decode_datastream_payload(transposed.to_bridge_dict(), encoded_streams=(other_wave, aer))
    wrong_mode = replace(packet, waveform_mode="spike")
    with pytest.raises(DatastreamValidationError, match="waveform_mode"):
        decode_datastream_payload(wrong_mode.to_bridge_dict(), encoded_streams=(wave, aer))


def test_receiver_requires_streams_and_bounded_output() -> None:
    """Keep packet-only checks separate and enforce an inclusive integer cell budget."""
    samples = np.zeros((8, 4), dtype=np.int16)
    packet, pair = _capture(samples, samples)
    payload = packet.to_bridge_dict()
    absent: Any = None
    with pytest.raises(DatastreamValidationError, match="both encoded"):
        decode_datastream_payload(payload, encoded_streams=absent)
    for budget in (True, 0, 31):
        with pytest.raises(DatastreamValidationError, match="max_samples"):
            decode_datastream_payload(payload, encoded_streams=pair, max_samples=budget)


def test_receiver_public_surface() -> None:
    """Expose the paired operation without re-exporting low-level decoder classes."""
    assert "decode_datastream_payload" in scpn_neurocore.__all__
    assert scpn_neurocore.decode_datastream_payload is decode_datastream_payload
    assert not hasattr(scpn_neurocore, "WaveformCodec")


@pytest.mark.parametrize("mode", ["full", "waveform", "spike", "lossless", "lossless_rice"])
def test_waveform_detection_count_is_independent_of_aer(mode: str) -> None:
    """Verify a single waveform excursion against a silent external raster."""
    samples = np.zeros((256, 2), dtype=np.int16)
    samples[128, 1] = -1000
    packet, pair = _capture(samples, np.zeros_like(samples), mode)
    expected = int(mode in ("spike", "waveform", "full"))
    assert packet.waveform_metrics["n_spikes_detected"] == expected
    decoded, raster = decode_datastream_payload(packet.to_bridge_dict(), encoded_streams=pair)
    assert not raster.any()
    if decoded.spike_raster is not None:
        assert decoded.spike_raster[128, 1] == 1
    for wrong in (1 - expected, bool(expected), float(expected)):
        changed = replace(
            packet,
            waveform_metrics={**packet.waveform_metrics, "n_spikes_detected": wrong},
        )
        with pytest.raises(DatastreamValidationError, match="n_spikes_detected"):
            decode_datastream_payload(changed.to_bridge_dict(), encoded_streams=pair)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("original_bits", 31),
        ("original_bits", 32.0),
        ("codec_type", "delta"),
        ("lossless", False),
        ("lossless", 1),
        ("bytes_per_event", 0.0),
        ("compression_ratio", 1.0),
    ],
)
def test_reject_inconsistent_aer_metrics(field: str, value: int | float | str) -> None:
    """Reject a rehashed packet whose coding or byte costs contradict the AER file."""
    samples = np.zeros((8, 4), dtype=np.int16)
    packet, pair = _capture(samples, samples)
    changed = replace(packet, aer_metrics={**packet.aer_metrics, field: value})
    with pytest.raises(DatastreamValidationError, match=field):
        decode_datastream_payload(changed.to_bridge_dict(), encoded_streams=pair)


@pytest.mark.parametrize("mode", ["full", "waveform", "spike", "lossless", "lossless_rice"])
@pytest.mark.parametrize(
    "field",
    [
        "original_bytes",
        "compression_ratio",
        "lossless_spikes",
        "n_templates",
        "spike_bytes",
        "snippet_bytes",
        "background_bytes",
    ],
)
def test_reject_inconsistent_waveform_metrics(mode: str, field: str) -> None:
    """Rehash altered waveform costs while preserving the two encoded streams."""
    samples = np.zeros((256, 2), dtype=np.int16)
    samples[128, 1] = -1000
    packet, pair = _capture(samples, np.zeros_like(samples), mode)
    current = packet.waveform_metrics[field]
    invalid = (
        (not current, int(current)) if isinstance(current, bool) else (current + 1, bool(current))
    )
    for value in invalid:
        changed = replace(packet, waveform_metrics={**packet.waveform_metrics, field: value})
        with pytest.raises(DatastreamValidationError, match=field):
            decode_datastream_payload(changed.to_bridge_dict(), encoded_streams=pair)


@pytest.mark.parametrize("field", ["mean_spike_rate", "mean_utilization"])
@pytest.mark.parametrize("rows", [1, 63, 64, 65, 129])
def test_reject_false_rolling_telemetry(rows: int, field: str) -> None:
    """Check per-tick rounding and refuse a plausible mean with valid lifetime counts."""
    activity = np.zeros((rows, 3), dtype=np.int8)
    activity[::2, 0] = 1
    activity[::3, 1] = 1
    activity[0] = 1
    packet, pair = _capture(np.zeros_like(activity), activity)
    payload = json.loads(json.dumps(packet.to_bridge_dict()))
    _, restored = decode_datastream_payload(payload, encoded_streams=pair)
    np.testing.assert_array_equal(restored, activity)
    layer = payload["telemetry"]["layers"]["input"]
    counts = [int(row.sum()) for row in activity[-64:]]
    assert layer["mean_spike_rate"] == sum(counts) / len(counts)
    assert layer["mean_utilization"] == sum(n * 100 // 3 for n in counts) / len(counts)
    layer[field] = 0.0
    changed = replace(packet, telemetry=payload["telemetry"])
    with pytest.raises(DatastreamValidationError, match=field):
        decode_datastream_payload(changed.to_bridge_dict(), encoded_streams=pair)


def test_reject_unmapped_rolling_telemetry() -> None:
    """Two layer histories cannot be assigned to a single raster without a map."""
    samples = np.zeros((4, 2), dtype=np.int16)
    packet, pair = _capture(samples, samples)
    layer = {**packet.telemetry["layers"]["input"], "tick_count": 2}
    telemetry = {**packet.telemetry, "layers": {"first": layer, "second": layer}}
    with pytest.raises(DatastreamValidationError, match="one telemetry layer"):
        decode_datastream_payload(
            replace(packet, telemetry=telemetry).to_bridge_dict(), encoded_streams=pair
        )
