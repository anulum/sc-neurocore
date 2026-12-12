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
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.edge.telemetry import DeviceTelemetry
from sc_neurocore.spike_codec import AERSpikeCodec, WaveformCodec
from scpn_neurocore import (
    DatastreamValidationError,
    SCNeuroCoreDatastreamPacket,
    build_datastream_packet,
    decode_datastream_payload,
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


@pytest.mark.parametrize("mode", ["lossless", "lossless_rice"])
@pytest.mark.parametrize("silent", [True, False])
def test_original_streams_follow_packet_across_json(mode: str, silent: bool) -> None:
    """Decode the captured bytes and detect substitution of either stream."""
    samples = np.arange(32, dtype=np.int16).reshape(8, 4)
    raster = np.zeros_like(samples)
    if not silent:
        raster[2:4, 1] = 1
    captured: list[tuple[bytes, bytes]] = []
    packet = build_datastream_packet(
        waveform=samples,
        spike_raster=raster,
        source_name="capture",
        source_mode="fixture",
        waveform_codec=WaveformCodec(mode=mode, backend="python"),
        aer_codec=AERSpikeCodec(backend="python"),
        on_encoded=captured.append,
    )
    (pair,) = captured
    waveform, aer = pair
    payload = json.loads(json.dumps(packet.to_bridge_dict()))
    validate_datastream_payload(payload, encoded_streams=pair)
    decoded = WaveformCodec.decompress(waveform, backend="python")
    np.testing.assert_array_equal(decoded.waveform, samples)
    np.testing.assert_array_equal(AERSpikeCodec(backend="python").decompress(aer), raster)

    for invalid, reason in (
        (
            (waveform[:-1] + bytes([waveform[-1] ^ 1]), aer),
            "waveform stream does not match packet digest",
        ),
        ((aer, waveform), "waveform stream does not match"),
        ((waveform, aer[:-1]), "aer stream does not match"),
        ((b"", aer), "waveform stream must be non-empty bytes"),
        ((waveform, bytearray(aer)), "aer stream must be non-empty bytes"),
        ((waveform,), "byte pair"),
        ([waveform, aer], "byte pair"),
    ):
        incoming: Any = invalid
        with pytest.raises(DatastreamValidationError, match=reason):
            validate_datastream_payload(payload, encoded_streams=incoming)
    payload["source_name"] = "changed"
    with pytest.raises(DatastreamValidationError, match="packet_sha256"):
        validate_datastream_payload(payload, encoded_streams=pair)


def test_capture_requires_valid_metadata_and_propagates_write_failures() -> None:
    """Keep invalid packets out of the sink and surface a failed delivery."""
    samples = np.ones((8, 4), dtype=np.int16)
    captured: list[tuple[bytes, bytes]] = []
    with pytest.raises(DatastreamValidationError, match="strict finite JSON"):
        build_datastream_packet(
            waveform=samples,
            spike_raster=samples,
            source_name="capture",
            source_mode="fixture",
            on_encoded=captured.append,
            metadata={"value": float("nan")},
        )
    assert captured == []

    def unavailable(pair: tuple[bytes, bytes]) -> None:
        """Report the unavailable recording destination."""
        raise OSError("destination unavailable")

    with pytest.raises(OSError, match="destination unavailable"):
        build_datastream_packet(
            waveform=samples,
            spike_raster=samples,
            source_name="capture",
            source_mode="fixture",
            on_encoded=unavailable,
        )


def _publish_window(
    directory: Path, mode: str, active: bool, backend: str, events: AERSpikeCodec
) -> None:
    """Write one bridge packet and its two original streams without raw arrays."""
    directory.mkdir(parents=True)
    samples = np.zeros((65, 4), dtype=np.int16)
    if mode in ("lossless", "lossless_rice"):
        samples[:] = np.arange(samples.size, dtype=np.int16).reshape(samples.shape)
        samples[0, :2] = (-32768, 32767)
    elif active:
        samples[:, 2] = 7
        samples[32, 3] = -1024
    raster = np.zeros(samples.shape, dtype=np.int8)
    if active:
        raster[::8, :2] = 1
    pairs: list[tuple[bytes, bytes]] = []
    packet = build_datastream_packet(
        waveform=samples,
        spike_raster=raster,
        source_name=directory.name,
        source_mode="fixture",
        waveform_codec=WaveformCodec(mode=mode, backend=backend),
        aer_codec=events,
        metadata={"sample_period_ns": 1000, "first_tick": 17},
        on_encoded=pairs.append,
    )
    ((wave, aer),) = pairs
    (directory / "packet.json").write_bytes(
        json.dumps(packet.to_bridge_dict(), sort_keys=True).encode()
    )
    (directory / "waveform.bin").write_bytes(wave)
    (directory / "events.bin").write_bytes(aer)


def _window_report(directory: Path, mode: str, active: bool, backend: str) -> dict[str, str]:
    """Compare exact event positions and mode-specific outputs after a disk read."""
    assert sorted(p.name for p in directory.iterdir()) == [
        "events.bin",
        "packet.json",
        "waveform.bin",
    ]
    evidence = (directory / "packet.json").read_bytes()
    pair = (directory / "waveform.bin").read_bytes(), (directory / "events.bin").read_bytes()
    payload = json.loads(evidence)
    decoded, raster = decode_datastream_payload(
        payload, encoded_streams=pair, backend=backend, max_samples=260
    )
    assert payload["source_name"] == directory.name
    assert payload["metadata"] == {"sample_period_ns": 1000, "first_tick": 17}
    assert payload["waveform_mode"] == decoded.mode == mode
    expected = np.zeros((65, 4), dtype=np.int8)
    if active:
        expected[::8, :2] = 1
    np.testing.assert_array_equal(raster, expected)
    report = {
        "packet": hashlib.sha256(evidence).hexdigest(),
        "waveform": hashlib.sha256(pair[0]).hexdigest(),
        "aer": hashlib.sha256(pair[1]).hexdigest(),
        "raster": hashlib.sha256(raster.tobytes()).hexdigest(),
    }
    samples = decoded.waveform
    if mode in ("lossless", "lossless_rice"):
        assert decoded.lossless_waveform and decoded.spike_raster is None
        assert samples is not None
        original = np.arange(260, dtype=np.int16).reshape(65, 4)
        original[0, :2] = (-32768, 32767)
        np.testing.assert_array_equal(samples, original)
        report["samples"] = hashlib.sha256(samples.astype("<i2", copy=False).tobytes()).hexdigest()
    else:
        assert not decoded.lossless_waveform and decoded.spike_raster is not None
        detected = np.zeros_like(expected)
        detected[32, 3] = int(active)
        np.testing.assert_array_equal(decoded.spike_raster, detected)
        report["detector"] = hashlib.sha256(decoded.spike_raster.tobytes()).hexdigest()
        if mode == "spike":
            assert samples is None
        else:
            assert samples is not None and np.isfinite(samples).all()
            assert (samples[32, 3] < 0) == active
            report["reconstruction"] = hashlib.sha256(
                samples.astype("<f4", copy=False).tobytes()
            ).hexdigest()
    return report


def paired_receipt(folder: Path, backend: str, *, writing: bool) -> dict[str, dict[str, str]]:
    """Verify each installed writer locally and each opposite reader after transfer."""
    reports = {}
    events = AERSpikeCodec(backend=backend)
    assert events.backend == backend
    for mode in ("lossless", "lossless_rice", "spike", "waveform", "full"):
        for activity in ("active", "silent"):
            case = f"{mode}-{activity}"
            directory = folder / case
            active = activity == "active"
            if writing:
                _publish_window(directory, mode, active, backend, events)
            reports[case] = _window_report(directory, mode, active, backend)
    return reports


def test_paired_receipt_after_relocation(tmp_path: Path) -> None:
    """Reopen ten packets without the producer and refuse changed stream bytes."""
    source = tmp_path / "source"
    expected = paired_receipt(source, "python", writing=True)
    received = source.rename(tmp_path / "received")
    assert paired_receipt(received, "python", writing=False) == expected
    assert len(expected) == 10
    assert expected["spike-active"]["detector"] != expected["spike-silent"]["detector"]
    assert (
        expected["waveform-active"]["reconstruction"] != expected["full-active"]["reconstruction"]
    )
    assert expected["lossless-active"]["raster"] != expected["lossless-silent"]["raster"]
    case = received / "lossless-active"
    (case / "events.bin").write_bytes((received / "lossless-silent" / "events.bin").read_bytes())
    with pytest.raises(DatastreamValidationError, match="aer stream does not match"):
        paired_receipt(received, "python", writing=False)


@pytest.mark.parametrize("stream", ["waveform", "aer"])
def test_recomputed_packet_digest_does_not_certify_encoded_size(stream: str) -> None:
    """Reject a contradictory metric even with valid packet and stream hashes."""
    samples = np.arange(32, dtype=np.int16).reshape(8, 4)
    captured: list[tuple[bytes, bytes]] = []
    packet = build_datastream_packet(
        waveform=samples,
        spike_raster=np.zeros_like(samples),
        source_name="silent",
        source_mode="fixture",
        on_encoded=captured.append,
    )
    (pair,) = captured
    if stream == "waveform":
        field = "compressed_bytes"
        size = len(pair[0])
        metrics: dict[str, Any] = packet.waveform_metrics
    else:
        field = "compressed_bits"
        size = len(pair[1]) * 8
        metrics = packet.aer_metrics
    assert metrics[field] == size
    for wrong in (size + 1, float(size), True, 0):
        metrics[field] = wrong
        payload = json.loads(json.dumps(packet.to_bridge_dict()))
        with pytest.raises(DatastreamValidationError, match=field):
            validate_datastream_payload(payload, encoded_streams=pair)
    del metrics[field]
    with pytest.raises(DatastreamValidationError, match=field):
        validate_datastream_payload(packet.to_bridge_dict(), encoded_streams=pair)
    metrics[field] = size
    validate_datastream_payload(packet.to_bridge_dict(), encoded_streams=pair)
