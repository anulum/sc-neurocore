# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Simulation of the stochastic source benches


"""Run the two source benches in Icarus and check their waveform option."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.neuron_rtl_support import build, needs_icarus
from tools.host_limits import time_limit

HDL = Path(__file__).resolve().parents[1] / "hdl"

pytestmark = needs_icarus


@pytest.mark.parametrize(
    ("module", "summary"),
    [
        ("sc_decorrelator", "PASS: 4098 words, 4 streams"),
        ("sc_halton16_source", "PASS: 65540 enabled, 6 disabled"),
    ],
)
def test_source_bench(tmp_path: Path, module: str, summary: str) -> None:
    """Each bench finishes all its checks and writes a waveform only on request."""
    name = f"tb_{module}"
    command = build(
        tmp_path,
        f"module bench; {name} test(); endmodule",
        (HDL / f"{name}.v").read_text(encoding="utf-8"),
        (HDL / f"{module}.v").read_text(encoding="utf-8"),
    )
    waveform = tmp_path / f"{name}.vcd"
    for options in ([], ["+VCD"]):
        run = subprocess.run(
            [*command, *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
            timeout=time_limit(60),
        )
        assert run.stderr == ""
        assert run.stdout.splitlines()[-1] == summary
        assert waveform.exists() == bool(options)
    assert waveform.stat().st_size > 0
