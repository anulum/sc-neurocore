# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Yosys synthesis tests of the Benda-Herz and SC rate adaptation RTL

"""The hardware units of both rate adaptation models can be synthesised."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from tests.toolchain_support import require_executable
from tools.host_limits import time_limit

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("stem", ["benda_herz", "sc_stochastic_rate_adaptation"])
def test_yosys_synthesizes_catalogue_unit(stem: str) -> None:
    """Yosys reads, synthesises and checks the unit without an error."""
    rtl = ROOT / f"hdl/formal/catalogue/{stem}.v"
    result = subprocess.run(
        [require_executable("yosys"), "-q", "-p", f"read_verilog {rtl}; synth -top {stem}; check"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        # Yosys waits for ABC to echo its full command, including long temporary paths.
        env={**os.environ, "COLUMNS": "32768"},
        timeout=time_limit(20),
    )
    assert result.returncode == 0, result.stderr
