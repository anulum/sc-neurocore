# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Chiplet output arbitration

"""Exercise local and transit arbitration on a fully connected three-die package."""

from __future__ import annotations

from itertools import permutations
from pathlib import Path
import subprocess

import pytest

from sc_neurocore.chiplet import (
    ChipletDie,
    ChipletGenerator,
    ChipletTopology,
    InterposerLink,
    RoutingTable,
)
from tools.host_limits import time_limit


def test_each_output_keeps_its_stalled_source(tmp_path: Path) -> None:
    """Vary all three arrivals and the eight combinations of output readiness."""
    root = Path(__file__).resolve().parents[2]
    topology = ChipletTopology(
        dies=[ChipletDie(die_id=i) for i in range(3)],
        links=[InterposerLink(a, b) for a, b in permutations(range(3), 2)],
    )
    files = ChipletGenerator().generate(topology, routing={}).to_dict()
    die = tmp_path / "sc_chiplet_die_0.sv"
    die.write_text(files[die.name], encoding="utf-8")
    image = tmp_path / "grants.vvp"
    subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-s",
            "tb",
            "-o",
            image,
            die,
            root / "hdl/sc_aer_router.v",
            root / "hdl/sc_aer_priority_queue.v",
            root / "tests/fixtures/chiplet/stalled_grants.sv",
        ],
        check=True,
        timeout=time_limit(60),
    )
    result = subprocess.run(
        ["vvp", image, "+RETAIN=1"],
        text=True,
        capture_output=True,
        timeout=time_limit(30),
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "1 2744 0 0 0 1152 1176 2744" in result.stdout.splitlines()


@pytest.mark.parametrize("decorrelate", [False, True])
def test_package_holds_a_stalled_relay_packet(tmp_path: Path, decorrelate: bool) -> None:
    """Fill the last bridge and inject a competing spike through the middle die."""
    root = Path(__file__).resolve().parents[2]
    ring = ChipletTopology.ring(3)
    for die, rate in zip(ring.dies, (200, 125, 80), strict=True):
        die.clock_mhz = rate
    transit, local = RoutingTable(0), RoutingTable(1)
    for tag in range(9):
        transit.add_route(tag, 2, tag, -102 - tag)
    local.add_route(5, 2, 19, 127)
    design = ChipletGenerator().generate(
        ring, routing={0: transit, 1: local}, decorrelate_links=decorrelate
    )
    paths = []
    for name, body in design.to_dict().items():
        if name.endswith(".sv"):
            path = tmp_path / name
            path.write_text(body, encoding="utf-8")
            paths.append(path)
    image = tmp_path / "relay.vvp"
    subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-s",
            "tb",
            "-o",
            image,
            *paths,
            root / "hdl/sc_aer_router.v",
            root / "hdl/sc_aer_priority_queue.v",
            root / "hdl/sc_cdc_primitives.v",
            root / "tests/fixtures/chiplet/relay_backpressure.sv",
        ],
        check=True,
        timeout=time_limit(60),
    )
    result = subprocess.run(["vvp", image], text=True, capture_output=True, timeout=time_limit(30))
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "RELAY_PASS" in result.stdout.splitlines()
