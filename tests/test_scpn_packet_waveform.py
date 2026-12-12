# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCPN packet waveform fidelity

"""Exercise the public bridge with values that a float32 conversion would change."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from sc_neurocore.edge.telemetry import DeviceTelemetry
from sc_neurocore.spike_codec import WaveformCodec
from scpn_neurocore import (
    DatastreamValidationError,
    SCNeuroCoreDatastreamPacket,
    build_datastream_packet,
    validate_datastream_payload,
)


def _packet(samples: np.ndarray[Any, Any], mode: str) -> SCNeuroCoreDatastreamPacket:
    """Build a packet with a deterministic activity pattern of matching size."""
    return build_datastream_packet(
        waveform=samples,
        spike_raster=np.ones(samples.shape, dtype=np.int8),
        source_name="waveform",
        source_mode="fixture",
        waveform_codec=WaveformCodec(mode=mode, backend="python"),
    )


@pytest.mark.parametrize("mode", ["lossless", "lossless_rice"])
def test_packet_preserves_sample_bytes(mode: str) -> None:
    """Bind column-major floating and integer arrays to the exact signed samples."""
    samples = np.array([[-32768, 0, 32767, -1], [2, -8, 7, 10]], dtype=np.int16)
    encoded, _ = WaveformCodec(mode=mode, backend="python").compress(samples)
    decoded = WaveformCodec.decompress(encoded, backend="python")
    np.testing.assert_array_equal(decoded.waveform, samples)
    for dtype in (np.int16, np.int64, np.float32, np.float64):
        matrix = np.asfortranarray(samples, dtype=dtype)
        packet = _packet(matrix, mode)
        validate_datastream_payload(packet.to_bridge_dict())
        assert packet.waveform_bytes_sha256 == hashlib.sha256(encoded).hexdigest()
        np.testing.assert_array_equal(matrix, samples)


@pytest.mark.parametrize("mode", ["lossless", "lossless_rice"])
@pytest.mark.parametrize(
    ("samples", "reason"),
    [
        (np.array([[np.nextafter(1.0, 2.0)]]), "integer"),
        (np.array([[np.nextafter(-32768.0, -32769.0)]]), "integer"),
        (np.array([[np.nextafter(0.0, 1.0)]]), "integer"),
        (np.array([[np.nan]]), "finite"),
        (np.array([[np.inf]]), "finite"),
        (np.array([[-32769]]), "int16"),
        (np.array([[32768]], dtype=np.float16), "int16"),
        (np.array([[2**64 - 1]], dtype=np.uint64), "int16"),
        (np.array([[1 + 2j]]), "real numeric"),
        (np.array([["7"]]), "real numeric"),
        (np.array([[1]], dtype=object), "real numeric"),
    ],
)
def test_packet_refuses_inexact_samples(
    samples: np.ndarray[Any, Any], reason: str, mode: str
) -> None:
    """Reject invalid input before either lossless codec can hash a different value."""
    with pytest.raises(DatastreamValidationError, match=reason):
        _packet(samples, mode)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("waveform", np.ones(2), "waveform must be two-dimensional"),
        ("waveform", np.ones((0, 2)), "waveform dimensions"),
        ("spike_raster", np.ones(2), "spike_raster must be two-dimensional"),
        ("spike_raster", np.ones((2, 0)), "spike_raster dimensions"),
        ("source_mode", "unknown", "source_mode"),
    ],
)
def test_invalid_packet_inputs(field: str, value: Any, reason: str) -> None:
    """Reject malformed source matrices and unknown origins before encoding."""
    inputs: dict[str, Any] = dict(
        waveform=np.ones((2, 2)),
        spike_raster=np.ones((2, 2)),
        source_mode="fixture",
        source_name="test",
    )
    inputs[field] = value
    with pytest.raises(DatastreamValidationError, match=reason):
        build_datastream_packet(**inputs)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("schema_version", "unknown", "schema_version"),
        ("waveform_mode", " ", "waveform_mode"),
        ("source_mode", "unknown", "source_mode"),
        ("hashes", None, "hashes must be present"),
        ("waveform_metrics", [], "waveform_metrics must be present"),
        ("telemetry.layers", {" ": {}}, "layer_id"),
        ("telemetry.layers", {"input": []}, "telemetry mapping"),
        ("aer_metrics.n_spikes", 0, "total_spikes must match"),
    ],
)
def test_reject_corrupt_packet_fields(field: str, value: Any, reason: str) -> None:
    """Identify invalid evidence before checking the overall digest."""
    payload = _packet(np.ones((8, 4)), "lossless").to_bridge_dict()
    *keys, name = field.split(".")
    target = payload
    for key in keys:
        target = target[key]
    target[name] = value
    with pytest.raises(DatastreamValidationError, match=reason):
        validate_datastream_payload(payload)


def test_packet_duration_must_match_both_streams() -> None:
    """Reject a shared matrix shape that disagrees with the captured ticks."""
    payload = _packet(np.ones((8, 4)), "lossless").to_bridge_dict()
    payload.update(waveform_shape=[9, 4], spike_shape=[9, 4])
    with pytest.raises(DatastreamValidationError, match="total_ticks must match"):
        validate_datastream_payload(payload)


@pytest.mark.parametrize("rows", [1, 63, 64, 65, 129, 4097])
@pytest.mark.parametrize("silent_tail", [True, False])
def test_packet_telemetry_matches_device_history(rows: int, silent_tail: bool) -> None:
    """Retain lifetime counts and per-tick rounding across the ring boundary."""
    raster = np.zeros((rows, 6), dtype=np.int8)[:, ::2]
    raster[::2, 0] = 1
    raster[::3, 1] = 1
    raster[::5, 2] = 1
    if silent_tail:
        raster[-64:] = 0

    expected = DeviceTelemetry()
    for tick in raster:
        expected.record("sensor", int(tick.sum()), 3)

    packet = build_datastream_packet(
        waveform=np.zeros_like(raster),
        spike_raster=raster,
        layer_id="sensor",
        source_name="history",
        source_mode="fixture",
        waveform_codec=WaveformCodec(mode="lossless_rice", backend="python"),
    )
    validate_datastream_payload(packet.to_bridge_dict())
    assert packet.telemetry == expected.summary()
    assert packet.telemetry["total_spikes"] == int(raster.sum())
    assert packet.telemetry["total_ticks"] == rows
