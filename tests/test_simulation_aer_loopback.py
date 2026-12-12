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

import pytest

from examples.simulation_aer_loopback import EventRecorder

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
