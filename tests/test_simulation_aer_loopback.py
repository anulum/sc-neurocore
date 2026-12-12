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
import runpy
import sys

import numpy as np
import pytest

from examples.simulation_aer_loopback import EventRecorder, analyse_window
from sc_neurocore.comm import AERSender, AERTransfer, receive_aer_packet, send_aer_packet
from sc_neurocore.spike_codec import AERSpikeCodec

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/simulation_aer_loopback.py"


def test_example_preserves_absolute_ticks_and_silence(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify actual complete, late and silent captures from the default command."""
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE)])
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    reports = json.loads(capsys.readouterr().out)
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
