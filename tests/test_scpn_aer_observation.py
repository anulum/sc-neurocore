# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Absolute clocks for offline SCPN observations

"""Check simulated population activity and lossless clock conversion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from examples.scpn_aer_observation import (
    WINDOWS,
    capture_metadata,
    control_fractions,
    event_window,
    main,
    monitor_capture,
    monitor_raster,
    observe,
    phase_capture,
    phase_report,
    replay_window,
    verified_transfer,
)
from sc_neurocore.comm import AERTransfer
from sc_neurocore.spike_codec import AERSpikeCodec, WaveformCodec
from scpn_neurocore import (
    DatastreamValidationError,
    build_datastream_packet,
    validate_datastream_payload,
)


@pytest.mark.parametrize(
    "start,stop,drive,counts",
    [(0, 61, 23, [11, 5, 2, 0]), (6, 17, 12, [3, 2, 1, 0]), (0, 17, 0, [0, 0, 0, 0])],
)
def test_simulated_observation_windows(
    start: int, stop: int, drive: int, counts: list[int]
) -> None:
    """Keep late monitor offsets, concurrent events and inactive channels."""
    raster = monitor_raster(start, stop, drive, 0.001)
    transfer = AERTransfer(stop - start, 4, 0, int(bool(drive)), start * 1000, 1000)
    begin, end, events = event_window(raster, transfer, 1_000_000)
    assert (begin, end) == (start * 1_000_000, stop * 1_000_000)
    assert raster.sum(axis=0).tolist() == counts
    assert events == [
        (step * 1_000_000, channel)
        for step in range(start, drive)
        for channel, period in enumerate((2, 4, 8))
        if (step + 1) % period == 0
    ]


@pytest.mark.parametrize("hidden", [0, 1])
def test_missing_observation_is_not_silence(hidden: int) -> None:
    """Refuse missing activity before Control, then recover the exact observed cells."""
    samples = np.array([[1, 0], [0, hidden]], dtype=np.int8)
    raster = np.ma.array(samples, mask=[[False, False], [False, True]])
    transfer = AERTransfer(2, 2, 0, 1, 4, 2)
    with pytest.raises(ValueError, match="masked"):
        event_window(raster, transfer, 1_000_000)
    with pytest.raises(ValueError, match="masked"):
        observe(raster, transfer, 1_000_000)
    raster.mask = False
    expected = [(4000, 0)]
    if hidden:
        expected.append((6000, 1))
    assert event_window(raster, transfer, 1_000_000) == (4000, 8000, expected)


@pytest.mark.parametrize("value", [-1, 2, 0.5, np.nan, np.inf])
def test_nonbinary_observation_is_not_a_spike(value: float) -> None:
    """Reject invalid cell values before counting events or computing fractions."""
    with pytest.raises(ValueError, match="binary"):
        event_window(np.array([[0.0], [value]]), AERTransfer(2, 1, 0, 1), 1000)


def test_observation_requires_channels() -> None:
    """A silent observation still needs at least one feature channel."""
    with pytest.raises(ValueError, match="channel"):
        event_window(np.zeros((2, 0), dtype=np.int8), AERTransfer(2, 0, 0, 0), 1000)


def test_fractional_spike_with_integral_bounds() -> None:
    """Reject the event even when both endpoints convert exactly."""
    raster = np.array([[0], [1], [0]], dtype=np.int8)
    with pytest.raises(ValueError, match="tick 700"):
        observe(raster, AERTransfer(3, 1, 0, 1, 600, 100), 3_000_000)


def test_nanosecond_precision_above_float_integer_range() -> None:
    """Keep the low bits of an absolute observation timestamp."""
    origin = 4_000_000_001
    assert event_window(
        np.ones((1, 1), dtype=np.int8), AERTransfer(1, 1, 0, 1, origin, 1), 256
    ) == (
        origin * 1_000_000_000 // 256,
        (origin + 1) * 1_000_000_000 // 256,
        [(origin * 1_000_000_000 // 256, 0)],
    )


def test_refuse_invalid_observation_window() -> None:
    """Reject inconsistent dimensions, clocks and empty inclusive durations."""
    transfer = AERTransfer(1, 1, 0, 0)
    silent = np.zeros((1, 1), dtype=np.int8)
    for raster, rate in ((silent, 0), (silent.T[:0], 1000), (silent, 1_000_000_000)):
        with pytest.raises(ValueError, match="positive clock|two nanoseconds"):
            event_window(raster, transfer, rate)


@pytest.mark.parametrize("start,stop,drive", [(0, 61, 23), (6, 17, 12), (0, 17, 0)])
def test_verified_simulation_transfer(start: int, stop: int, drive: int) -> None:
    """Align lossless input samples and received events on the original clock."""
    samples, raster = monitor_capture(start, stop, drive, 0.001)
    expected = np.zeros((stop - start, 4), dtype=np.int16)
    expected[: drive - start] = (4, 2, 1, 0)
    np.testing.assert_array_equal(samples, expected)
    decoded, transfer, frequency = verified_transfer(start, stop, drive, "python", "python")
    np.testing.assert_array_equal(decoded, raster)
    assert transfer.packet_count == int(bool(drive))
    assert transfer.timestamp_origin == start * 1000
    assert transfer.ticks_per_sample == 1000
    assert frequency == 1_000_000


def test_quiet_window_after_drive_ends() -> None:
    """Keep an empty late observation on its original clock after earlier activity."""
    decoded, transfer, frequency = verified_transfer(8, 9, 4, "python", "python")
    np.testing.assert_array_equal(decoded, np.zeros((1, 4), dtype=np.int8))
    assert transfer.packet_count == 0
    assert event_window(decoded, transfer, frequency) == (8_000_000, 9_000_000, [])


@pytest.mark.parametrize(
    "name,start,stop,drive", [("full", 0, 61, 23), ("late", 6, 17, 12), ("silent", 0, 17, 0)]
)
def test_replay_preserves_absolute_events(
    tmp_path: Path, name: str, start: int, stop: int, drive: int
) -> None:
    """Keep absolute events after moving all files and reject either damaged stream."""
    folder = tmp_path / name
    original = verified_transfer(start, stop, drive, "python", "python", save=folder)
    moved = tmp_path / "moved"
    moved.mkdir()
    folder = folder.rename(moved / name)
    restored = replay_window(moved, name, "python")
    assert event_window(*restored) == event_window(*original)
    for component in ("waveform.bin", "events.bin"):
        path = folder / component
        data = path.read_bytes()
        path.write_bytes(data[:-1])
        with pytest.raises(ValueError):
            replay_window(moved, name, "python")
        path.write_bytes(data)


def test_replay_requires_matching_window(tmp_path: Path) -> None:
    """Refuse stale clock and drive metadata even when the shape and hashes match."""
    folder = tmp_path / "silent"
    verified_transfer(3, 20, 0, "python", "python", save=folder)
    with pytest.raises(ValueError, match="unexpected simulation window"):
        replay_window(tmp_path, "silent", "python")
    (folder / "packet.json").write_bytes(b" " * 65537)
    with pytest.raises(ValueError, match="64 KiB"):
        replay_window(tmp_path, "silent", "python")


@pytest.mark.parametrize("field", ["source_name", "tick_hz", "aer_bytes_sha256"])
def test_replay_rejects_duplicate_fields(tmp_path: Path, field: str) -> None:
    """A valid final value must not conceal an earlier conflicting declaration."""
    folder = tmp_path / "full"
    verified_transfer(0, 61, 23, "python", "python", save=folder)
    packet = folder / "packet.json"
    data = packet.read_bytes()
    key = f'"{field}":'.encode()
    assert data.count(key) == 1
    packet.write_bytes(data.replace(key, key + b"null," + key))
    with pytest.raises(ValueError, match="duplicate field"):
        replay_window(tmp_path, "full", "python")


@pytest.mark.parametrize("name", ["full", "late", "silent"])
@pytest.mark.parametrize("component", ["waveform", "raster"])
def test_replay_checks_declared_drive(tmp_path: Path, name: str, component: str) -> None:
    """Reject a self-consistent packet with different samples or event times."""
    start, stop, drive = WINDOWS[name]
    samples, raster = monitor_capture(start, stop, drive, 0.001)
    if component == "waveform":
        samples[-1, 3] = 1
    elif name == "silent":
        raster[-1, 3] = 1
    else:
        raster[:, 0] = np.roll(raster[:, 0], 1)
    streams: list[tuple[bytes, bytes]] = []
    packet = build_datastream_packet(
        waveform=samples,
        spike_raster=raster,
        source_name="simulated_population",
        source_mode="simulation",
        waveform_codec=WaveformCodec(mode="lossless_rice", backend="python"),
        aer_codec=AERSpikeCodec(backend="python"),
        metadata=capture_metadata(start, drive),
        on_encoded=streams.append,
    )
    folder = tmp_path / name
    folder.mkdir()
    ((waveform, events),) = streams
    (folder / "waveform.bin").write_bytes(waveform)
    (folder / "events.bin").write_bytes(events)
    (folder / "packet.json").write_text(json.dumps(packet.to_bridge_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{component} disagrees with simulation schedule"):
        replay_window(tmp_path, name, "python")


@pytest.mark.parametrize("reader", ["--control-python", "--phase-python"])
def test_save_requires_reader(tmp_path: Path, reader: str) -> None:
    """Remove staged windows when the requested consumer interpreter cannot start."""
    target = tmp_path / "windows"
    missing = tmp_path / "missing-python"
    with pytest.raises(FileNotFoundError):
        main([reader, str(missing), "--save", str(target)])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("replace_window", [True, False])
def test_phase_replay_checks_every_window(tmp_path: Path, replace_window: bool) -> None:
    """Distinguish wrong length from wrong digest before invoking Phase."""
    folder = tmp_path / "windows"
    folder.mkdir()
    for name, params in WINDOWS.items():
        verified_transfer(*params, "python", "python", save=folder / name)
    target = folder / "silent" / "events.bin"
    if replace_window:
        target.write_bytes((folder / "late" / "events.bin").read_bytes())
        reason = "compressed_bits"
    else:
        data = bytearray(target.read_bytes())
        data[-1] ^= 1
        target.write_bytes(data)
        reason = "packet digest"
    with pytest.raises(DatastreamValidationError, match=f"aer stream does not match {reason}"):
        main(["--phase-python", str(tmp_path / "missing"), "--replay", str(folder)])


def test_numpy_clock_at_last_transport_tick() -> None:
    """Keep an exclusive endpoint above uint32 and exact JSON integer timestamps."""
    fields: Any = np.array([2, 1, 0, 1, 2**32 - 2, 1], dtype=np.uint32)
    transfer = AERTransfer(*fields)
    raster = np.array([[0], [1]], dtype=np.int8)
    rate: Any = np.uint32(256)
    with np.errstate(over="raise"):
        window = event_window(raster, transfer, rate)
    assert window == ((2**32 - 2) * 3906250, 2**32 * 3906250, [((2**32 - 1) * 3906250, 0)])
    json.dumps(window)


@pytest.mark.parametrize("rate", [True, 256.0, np.bool_(True)])
def test_invalid_observation_frequency(rate: Any) -> None:
    """A positive clock rate must be an integer count rather than a flag or float."""
    raster = np.ones((2, 1), dtype=np.int8)
    with pytest.raises(ValueError, match="integer"):
        event_window(raster, AERTransfer(2, 1, 0, 1), rate)


@pytest.mark.parametrize("field", [0, 1, 4, 5])
def test_boolean_observation_geometry(field: int) -> None:
    """Never turn a flag into a sample count, channel count or timestamp."""
    fields = [1, 1, 0, 1, 1, 1]
    fields[field] = True
    with pytest.raises(ValueError, match="integer"):
        event_window(np.ones((1, 1), dtype=np.int8), AERTransfer(*fields), 1)


@pytest.mark.parametrize(
    "report",
    [
        b"[]",
        b'{"late":{"aer_0":0.0}}',
        b'{"silent":{"aer_0":false}}',
        b'{"silent":{"aer_0":1.0}}',
        b'{"silent":{"aer_0":0.0,"aer_0":0.0}}',
        b'{"silent":{"aer_0":0.0,"aer_1":0.0}}',
    ],
)
def test_control_rejects_inconsistent_observations(report: bytes) -> None:
    """Silence requires an explicit zero fraction for each expected channel."""
    with pytest.raises(ValueError):
        control_fractions(report, {"silent": {"aer_0": 0.0}})


def test_control_silence() -> None:
    """The silent window still has a feature for every channel."""
    expected = {"silent": {"aer_0": 0.0}}
    assert control_fractions(b'{"silent":{"aer_0":0.0}}', expected) == expected


@pytest.mark.parametrize("name", WINDOWS)
def test_phase_packet_matches_original_streams(tmp_path: Path, name: str) -> None:
    """Check the derived packet against both streams without altering the saved recording."""
    folder = tmp_path / name
    verified_transfer(*WINDOWS[name], "python", "python", save=folder)
    before = {path: path.read_bytes() for path in folder.iterdir()}
    original = json.loads(before[folder / "packet.json"])
    pair = (before[folder / "waveform.bin"], before[folder / "events.bin"])
    payload, _, _ = phase_capture(tmp_path, name, "python")
    sent = json.loads(json.dumps(payload, allow_nan=False))
    validate_datastream_payload(sent, encoded_streams=pair)
    assert sent["metadata"]["capture_id"] == name
    assert sent["metadata"]["profile"] == "phase_decoded_1"
    assert sent["packet_sha256"] != original["packet_sha256"]
    assert sent["hashes"] == original["hashes"]
    assert {path: path.read_bytes() for path in folder.iterdir()} == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("layer_of_channel", [False, True]),
        ("rates_hz", [False, False]),
        ("rates_hz", [0, 0]),
        ("start_ns", False),
        ("spike_counts", [0.0, 0.0]),
        ("spike_counts", [0, 1]),
    ],
)
def test_phase_report_checks_numeric_types(field: str, value: object) -> None:
    """Reject flags and mistyped numbers even when Python considers them equal."""
    silent: dict[str, object] = {
        "start_ns": 0,
        "layer_of_channel": [0, 1],
        "spike_counts": [0, 0],
        "rates_hz": [0.0, 0.0],
    }
    expected = {"silent": silent}
    assert phase_report(json.dumps(expected, sort_keys=True).encode(), expected) == expected
    report = json.dumps({"silent": {**silent, field: value}}).encode()
    with pytest.raises(ValueError, match="Phase report"):
        phase_report(report, expected)
