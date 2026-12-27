# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Simulation recording and AER loopback example

"""Check the runnable simulation example and the clock observed over UDP."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from examples.simulation_aer_loopback import EventRecorder, analyse_window
from sc_neurocore.comm import AERSender, AERTransfer, receive_aer_packet, send_aer_packet
from sc_neurocore.spike_codec import AERSpikeCodec

ROOT = Path(__file__).resolve().parents[1]


def test_example_preserves_absolute_ticks_and_silence() -> None:
    """Verify actual complete, late and silent captures from the default command."""
    command = [sys.executable, "-P", "examples/simulation_aer_loopback.py"]
    ran = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    reports = json.loads(ran.stdout)
    assert [report["window"] for report in reports] == ["full", "late", "silent"]
    for report in reports:
        assert report["sender"] == report["receiver"] == "python"
        assert report["seed"] == 184
        assert report["channels"] == 20
        assert report["ticks_per_sample"] == 100
        assert report["ticks_per_second"] == 3_000_000
    for report, ticks, hz in zip(
        reports,
        [list(range(100, 7501, 200)), [700], []],
        [1140.0, 30_000 / 11, 0.0],
        strict=True,
    ):
        assert report["channel_spike_ticks"] == [ticks] * 20
        assert report["channel_rates_hz"] == pytest.approx([hz] * 20)
    assert [
        (
            row["rows"],
            row["origin"],
            row["first_tick"],
            row["last_tick"],
            row["events"],
            row["datagrams"],
        )
        for row in reports
    ] == [
        (1000, 0, 100, 7500, 760, 5),
        (11, 600, 700, 700, 20, 1),
        (17, 0, None, None, 0, 0),
    ]


def test_receiver_timeout_does_not_fabricate_events() -> None:
    """Return the real socket timeout unchanged when no datagram arrives."""
    with closing(EventRecorder()) as receiver:
        assert receiver.receive_packet() is None
        assert receiver.events == []


def test_received_channels_keep_distinct_spike_times_and_rates() -> None:
    """Recover staggered events and an inactive channel with a nonzero clock origin."""
    raster = np.zeros((8, 3), dtype=np.int8)
    raster[[0, 3, 7], [2, 0, 2]] = 1
    codec = AERSpikeCodec(backend="python")
    packet, _ = codec.compress(raster)
    with closing(EventRecorder()) as rx, closing(AERSender(port=rx.bound_port)) as tx:
        transfer = send_aer_packet(
            tx, packet, codec=codec, timestamp_origin=17, ticks_per_sample=125
        )
        received = receive_aer_packet(rx, transfer, codec=codec)
    ticks, rates = analyse_window(codec.decompress(received.packet), transfer)
    assert ticks == [[392], [], [17, 892]]
    assert rates == pytest.approx([3000.0, 0.0, 6000.0])


def test_analysis_rejects_transposed_window() -> None:
    """Refuse a swapped time and channel axis even if the sample count agrees."""
    transfer = AERTransfer(rows=8, channels=3, first_sequence=0, packet_count=0)
    with pytest.raises(ValueError, match="shape"):
        analyse_window(np.zeros((3, 8), dtype=np.int8), transfer)


def test_narrow_counter_ticks_round_trip_through_json() -> None:
    """Keep absolute ticks above the counter dtype and inactive channel positions."""
    counters = np.asarray([3, 3, 0, 1, 250, 125], dtype=np.uint8)
    raster = np.zeros((3, 3), dtype=np.int8)
    raster[[0, 1, 2], [2, 0, 2]] = 1
    with np.errstate(over="raise"):
        ticks, rates = analyse_window(raster, AERTransfer(*counters))
    assert json.loads(json.dumps(ticks)) == [[375], [], [250, 500]]
    assert rates == pytest.approx([8000, 0, 16000])


@pytest.mark.parametrize("value", [-1, 2])
def test_one_cell_cannot_describe_multiple_spikes(value: int) -> None:
    """Reject counts that would disagree with a single spike time."""
    raster = np.array([[0], [value]], dtype=np.int8)
    with pytest.raises(ValueError, match="binary"):
        analyse_window(raster, AERTransfer(2, 1, 0, 1))


@pytest.mark.parametrize("hidden", [0, 1])
def test_missing_channel_sample_requires_recovery(hidden: int) -> None:
    """Require all samples before including quiet time in a firing rate."""
    raster = np.ma.array([[1], [hidden]], mask=[[False], [True]], dtype=np.int8)
    transfer = AERTransfer(2, 1, 0, 1, 17, 100)
    with pytest.raises(ValueError, match="masked"):
        analyse_window(raster, transfer)
    raster.mask = False
    ticks, rates = analyse_window(raster, transfer)
    assert ticks == ([[17, 117]] if hidden else [[17]])
    assert rates == pytest.approx([15000 * (1 + hidden)])


@pytest.mark.parametrize("flag", [True, np.True_], ids=["python", "numpy"])
@pytest.mark.parametrize("field", [0, 1, 4, 5])
def test_transfer_flags_are_not_measurements(field: int, flag: Any) -> None:
    """Reject boolean row counts, channel counts, origins and strides.

    A transfer itself refuses NumPy's flags; Python's are integers to it, so the example does.
    """
    fields: list[Any] = [1, 1, 0, 1, 1, 1]
    fields[field] = flag
    with pytest.raises((TypeError, ValueError), match="integer"):
        analyse_window(np.ones((1, 1), dtype=np.int8), AERTransfer(*fields))


@pytest.mark.parametrize("field", [0, 1, 4, 5])
def test_numpy_flags_never_enter_a_transfer(field: int) -> None:
    """Refuse a NumPy flag when the transfer is made, before a window can be analysed."""
    fields: list[Any] = [1, 1, 0, 1, 1, 1]
    fields[field] = np.True_
    with pytest.raises(TypeError, match="integer"):
        AERTransfer(*fields)
