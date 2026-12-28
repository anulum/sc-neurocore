# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Paired receiver checks

"""Check agreement of the two decoded streams with independent metadata."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from typing import Any

import numpy as np
import pytest

import scpn_neurocore
from sc_neurocore.optimizer.surrogate_sc_optimizer import BenchmarkObservation
from sc_neurocore.spike_codec import AERSpikeCodec, WaveformCodec, probe_codec
from scpn_neurocore import (
    DatastreamValidationError,
    SCNeuroCoreDatastreamPacket,
    build_datastream_packet,
    decode_datastream_payload,
)


def _capture(
    samples: np.ndarray[Any, Any],
    raster: np.ndarray[Any, Any],
    mode: str = "lossless",
    *,
    observation: BenchmarkObservation | None = None,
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
        optimiser_observation=observation,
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


@pytest.mark.parametrize("mode", ["lossless", "lossless_rice", "spike", "waveform", "full"])
@pytest.mark.parametrize(
    "backend", [name for name in probe_codec("aer", "lossless").backend_choices if name != "auto"]
)
@pytest.mark.parametrize("missing", ["waveform", "spike_raster", "both"])
def test_missing_samples_do_not_reach_paired_receiver(
    mode: str, backend: str, missing: str
) -> None:
    """Refuse masked silence and accept a complete retry with the same timing metadata."""
    wave = np.zeros((65, 4), dtype=np.int16)
    wave[32, 3] = -1024
    spikes = np.zeros(wave.shape, dtype=np.int8)
    spikes[::8, :2] = 1
    waveform = np.ma.array(wave, mask=False)
    raster = np.ma.array(spikes, mask=False)
    if missing != "spike_raster":
        waveform[-1, -1] = np.ma.masked
    if missing != "waveform":
        raster[-1, -1] = np.ma.masked
    pairs: list[tuple[bytes, bytes]] = []
    codec = WaveformCodec(mode=mode, backend=backend)
    aer = AERSpikeCodec(backend=backend)
    timing = {"first_tick": 17, "sample_period_ns": 1000}
    with pytest.raises(DatastreamValidationError, match="masked"):
        build_datastream_packet(
            waveform=waveform,
            spike_raster=raster,
            source_name="paired",
            source_mode="fixture",
            waveform_codec=codec,
            aer_codec=aer,
            metadata=timing,
            on_encoded=pairs.append,
        )
    assert not pairs
    waveform.mask = False
    raster.mask = False
    packet = build_datastream_packet(
        waveform=waveform,
        spike_raster=raster,
        source_name="paired",
        source_mode="fixture",
        waveform_codec=codec,
        aer_codec=aer,
        metadata=timing,
        on_encoded=pairs.append,
    )
    (pair,) = pairs
    payload = packet.to_bridge_dict()
    assert payload["metadata"] == timing
    decoded, activity = decode_datastream_payload(payload, encoded_streams=pair, backend=backend)
    np.testing.assert_array_equal(activity, spikes)
    if mode in ("lossless", "lossless_rice"):
        np.testing.assert_array_equal(decoded.waveform, wave)


def test_callback_cannot_relabel_a_measured_pair() -> None:
    """Retain clock bounds and channel order even if the sender reuses its metadata."""
    samples = np.arange(16, dtype=np.int16).reshape(8, 2)
    raster = (samples % 3 == 0).astype(np.int8)
    channels = ["left", "right"]
    clock = {"first_tick": 17, "uncertainty_ns": 3}
    pairs: list[tuple[bytes, bytes]] = []

    def advance(pair: tuple[bytes, bytes]) -> None:
        """Start configuring the next acquisition while publishing this one."""
        pairs.append(pair)
        clock["first_tick"] += len(samples)
        clock["uncertainty_ns"] = 5
        channels.reverse()

    packet = build_datastream_packet(
        waveform=samples,
        spike_raster=raster,
        source_name="paired",
        source_mode="fixture",
        waveform_codec=WaveformCodec(mode="lossless", backend="python"),
        aer_codec=AERSpikeCodec(backend="python"),
        metadata={"clock": clock, "channels": channels},
        on_encoded=advance,
    )
    (pair,) = pairs
    payload = packet.to_bridge_dict()
    assert payload["metadata"] == {
        "clock": {"first_tick": 17, "uncertainty_ns": 3},
        "channels": ["left", "right"],
    }
    decoded, activity = decode_datastream_payload(payload, encoded_streams=pair)
    np.testing.assert_array_equal(decoded.waveform, samples)
    np.testing.assert_array_equal(activity, raster)


@pytest.mark.parametrize("hashed", [False, True])
@pytest.mark.parametrize("field", ["metadata", "telemetry"])
def test_bridge_export_owns_nested_values(hashed: bool, field: str) -> None:
    """Allow consumers to edit one export without changing earlier or future receipts."""
    samples = np.zeros((8, 2), dtype=np.int16)
    original, pair = _capture(samples, samples, "lossless")
    packet = replace(original, metadata={"clock": {"channel_ids": [4, 7]}})
    first = packet.to_bridge_dict()
    prior = json.loads(json.dumps(first))
    edited = packet.to_bridge_dict(include_packet_hash=hashed)
    if field == "metadata":
        edited[field]["clock"]["channel_ids"].reverse()
    else:
        edited[field]["layers"]["input"]["tick_count"] = 1
    assert first == prior
    assert packet.packet_sha256 == prior["packet_sha256"]
    assert packet.to_bridge_dict() == prior
    decode_datastream_payload(first, encoded_streams=pair)


def test_replaced_packet_owns_input_mappings() -> None:
    """Keep replacement evidence independent of both its constructor and predecessor."""
    data = np.zeros((8, 2), dtype=np.int16)
    original, pair = _capture(data, data, "lossless")
    first = original.packet_sha256
    order = [3, 5]
    packet = replace(original, metadata={"order": order})
    digest = packet.packet_sha256
    order.clear()
    assert packet.packet_sha256 == digest
    packet.telemetry["layers"]["input"]["tick_count"] = 2
    packet.aer_metrics.clear()
    packet.waveform_metrics.clear()
    assert original.packet_sha256 == first
    decode_datastream_payload(original.to_bridge_dict(), encoded_streams=pair)


def test_paired_metadata_ignores_copy_hooks() -> None:
    """Copy JSON containers even if a list subclass implements shared copies."""

    class ChannelOrder(list[int]):
        """A sender-owned list that retains its identity when copied."""

        def __deepcopy__(self, memo: dict[int, Any]) -> "ChannelOrder":
            """Simulate an application that shares channel order across copies."""
            return self

    samples = np.zeros((8, 2), dtype=np.int16)
    original, _ = _capture(samples, samples, "lossless")
    order = ChannelOrder([0, 1])
    packet = replace(original, metadata={"layout": (order, order)})
    digest = packet.packet_sha256
    next_order = deepcopy(order)
    next_order.reverse()
    assert order == [1, 0]
    assert packet.metadata["layout"] == ([0, 1], [0, 1])
    assert packet.packet_sha256 == digest


def test_deep_metadata_round_trip() -> None:
    """Keep deeply nested JSON independent and reject a circular acquisition record."""
    samples = np.zeros((8, 2), dtype=np.int16)
    original, _ = _capture(samples, samples, "lossless")
    channels: list[Any] = [1, 2]
    layout = channels
    for _ in range(550):
        layout = [layout]
    packet = replace(original, metadata={"layout": layout})
    expected = json.dumps(layout)
    channels.reverse()
    assert json.dumps(packet.to_bridge_dict()["metadata"]["layout"]) == expected
    channels.append(channels)
    with pytest.raises(DatastreamValidationError, match="nesting"):
        replace(original, metadata={"layout": channels}).to_bridge_dict()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_mode", []),
        ("source_mode", {}),
        ("mean_spike_rate", 10**400),
        ("mean_utilization", 10**400),
        ("power_mw", 10**400),
        ("accuracy_score", 10**400),
        ("mean_utilization", -1),
        ("mean_spike_rate", True),
    ],
    ids=[
        "array",
        "object",
        "rate-overflow",
        "utilization-overflow",
        "power-overflow",
        "accuracy-overflow",
        "negative",
        "boolean",
    ],
)
def test_invalid_json_fields_preserve_the_paired_capture(field: str, value: object) -> None:
    """Refuse invalid packet fields through both entry points and reuse the original pair."""
    samples = np.arange(64, dtype=np.int16).reshape(32, 2)
    activity = (samples % 3 == 0).astype(np.int8)
    observation = BenchmarkObservation(
        mac_count=128,
        bitstream_length=64,
        decorrelator="LFSR",
        mode="SC",
        precision_bits=8,
        lfsr_polynomial="x16+x15+x13+x4+1",
        luts_used=320,
        power_mw=7.5,
        latency_cycles=64,
        accuracy_score=0.998,
        is_critical_path=True,
    )
    packet, pair = _capture(samples, activity, observation=observation)
    payload = packet.to_bridge_dict()
    if field == "source_mode":
        payload[field] = value
        with pytest.raises(DatastreamValidationError, match=field):
            build_datastream_packet(
                waveform=samples,
                spike_raster=activity,
                source_name="paired",
                source_mode=payload[field],
            )
    elif field in {"power_mw", "accuracy_score"}:
        payload["optimiser_observation"][field] = value
    else:
        payload["telemetry"]["layers"]["input"][field] = value
    received = json.loads(json.dumps(payload, allow_nan=False))
    with pytest.raises(DatastreamValidationError, match=field):
        scpn_neurocore.validate_datastream_payload(received, encoded_streams=pair)
    with pytest.raises(DatastreamValidationError, match=field):
        decode_datastream_payload(received, encoded_streams=pair, backend="python")

    decoded, raster = decode_datastream_payload(
        packet.to_bridge_dict(), encoded_streams=pair, backend="python"
    )
    np.testing.assert_array_equal(decoded.waveform, samples)
    np.testing.assert_array_equal(raster, activity)
