# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the differences across a chip with OpenSTA

"""Apply each factor to a path between two registers and find it in the right delays.

A clock buffer drives each register, and a buffer lies between them. Every delay is fixed,
so the slacks can be worked out by hand: a buffer needs 0.2 ns, a register 0.3 ns from its
clock to its output, and the wire at each output 0.1001 ns.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import fields, replace
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    CornerType,
    DesignParams,
    MultiCornerAnalysis,
    OCVConfig,
    PDKConfig,
    PDKType,
    PVTCorner,
    SDCGenerator,
    SignoffGenerator,
)
from tests.test_asic_flow.cell_library import extracted_wires, timed_library
from tools.host_limits import time_limit

pytestmark = pytest.mark.skipif(shutil.which("sta") is None, reason="OpenSTA is required")

PAIR = """\
module pair (clk, rst_n, a, q);
  input clk, rst_n, a;
  output q;
  wire first_clk, second_clk, first, between;
  buf_1 first_buffer (.A(clk), .X(first_clk));
  buf_1 second_buffer (.A(clk), .X(second_clk));
  dfrtp_1 first_reg (.CLK(first_clk), .D(a), .RESET_B(rst_n), .Q(first));
  buf_1 data (.A(first), .X(between));
  dfrtp_1 second_reg (.CLK(second_clk), .D(between), .RESET_B(rst_n), .Q(q));
endmodule
"""
#: The wires with a resistance: the net at each output of the path, its driver and its end.
WIRES = {
    "first_clk": ("first_buffer:X", "first_reg:CLK"),
    "second_clk": ("second_buffer:X", "second_reg:CLK"),
    "first": ("first_reg:Q", "data:A"),
    "between": ("data:X", "second_reg:D"),
}
PORTS = {
    "clk": ("clk", "first_buffer:A", "second_buffer:A"),
    "rst_n": ("rst_n", "first_reg:RESET_B", "second_reg:RESET_B"),
    "a": ("a", "first_reg:D"),
    "q": ("second_reg:Q", "q"),
}
NEUTRAL = OCVConfig(1, 1, 1, 1, 1, 1, 1, 1)
BUFFER, REGISTER = 0.2, 0.3
#: 100 ohm times the load of the wire and of the pin at its end, in picofarads.
WIRE = 0.1 * (1 + 0.001)
PERIOD, RESERVE, SETUP, HOLD = 2.0, 0.2, 0.1, 0.05


def _slacks(factors: OCVConfig) -> dict[str, float]:
    """Work out both slacks of the path between the registers."""
    f = factors
    launch_early = BUFFER * f.clock_cell_early + WIRE * f.clock_net_early
    launch_late = BUFFER * f.clock_cell_late + WIRE * f.clock_net_late
    data_early = (REGISTER + BUFFER) * f.data_cell_early + 2 * WIRE * f.data_net_early
    data_late = (REGISTER + BUFFER) * f.data_cell_late + 2 * WIRE * f.data_net_late
    # Both clock buffers are alike
    return {
        "min": launch_early + data_early - (launch_late + HOLD + RESERVE),
        "max": PERIOD + launch_early - RESERVE - SETUP - launch_late - data_late,
    }


def _flow(folder: Path) -> tuple[PDKConfig, DesignParams]:
    """Write the routed netlist, its wires, its library and its constraints."""
    pdk = replace(PDKConfig.from_pdk_type(PDKType.CUSTOM), liberty_file="small.lib")
    design = DesignParams(
        top_module="pair", target_frequency_mhz=1000.0 / PERIOD, hold_uncertainty_ns=RESERVE
    )
    wires = extracted_wires("pair", WIRES | PORTS, dict.fromkeys(WIRES, 100.0))
    for name, text in {
        "small.lib": timed_library(),
        "pair_final.v": PAIR,
        "pair_final.spef": wires,
        "constraints.sdc": SDCGenerator.generate(pdk, design),
    }.items():
        (folder / name).write_text(text, encoding="utf-8")
    return pdk, design


def _run(folder: Path, script: str) -> subprocess.CompletedProcess[str]:
    """Run one script in OpenSTA."""
    (folder / "sta.tcl").write_text(script, encoding="utf-8")
    return subprocess.run(
        ["sta", "-exit", "sta.tcl"],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )


def _measured(folder: Path, factors: OCVConfig) -> dict[str, float]:
    """Return both slacks of the path between the registers as OpenSTA finds them."""
    pdk, design = _flow(folder)
    script = SignoffGenerator.generate_sta_script(pdk, design, factors)
    body, exit_, rest = script.rpartition("\nexit ")
    questions = "".join(
        f"\nputs {side}\nreport_checks -path_delay {side} -digits 6"
        " -from [get_pins first_reg/CLK] -to [get_pins second_reg/D]"
        for side in ("min", "max")
    )
    ended = _run(folder, body + questions + exit_ + rest)
    assert "Error" not in ended.stdout + ended.stderr
    return {
        side: float(slack)
        for side, slack in re.findall(
            r"^(min|max)\n.*?(\S+)   slack \(\w+\)$", ended.stdout, re.MULTILINE | re.DOTALL
        )
    }


def test_without_differences_every_delay_is_that_of_the_library(tmp_path: Path) -> None:
    """Agree with the sums, and with a script that states no factors."""
    measured = _measured(tmp_path, NEUTRAL)

    assert measured == {
        "min": pytest.approx(0.4502, abs=2e-6),
        "max": pytest.approx(0.9998, abs=2e-6),
    }
    assert measured == pytest.approx(_slacks(NEUTRAL), abs=2e-6)


@pytest.mark.parametrize("name", [field.name for field in fields(OCVConfig)])
def test_each_factor_reaches_its_own_delays(tmp_path: Path, name: str) -> None:
    """Change one factor, and only the slacks that depend on it by the sum change."""
    factors = replace(NEUTRAL, **{name: 0.8 if name.endswith("early") else 1.2})

    measured = _measured(tmp_path, factors)

    assert measured == pytest.approx(_slacks(factors), abs=2e-6)
    assert measured != pytest.approx(_slacks(NEUTRAL), abs=2e-3)


@pytest.mark.parametrize("factors", [OCVConfig(), OCVConfig.conservative()])
def test_all_factors_work_together(tmp_path: Path, factors: OCVConfig) -> None:
    """Take the early and the late side of every delay at once."""
    assert _measured(tmp_path, factors) == pytest.approx(_slacks(factors), abs=2e-6)


def _verdict(folder: Path, label: str = "") -> dict[str, float]:
    """Return the values that a run wrote."""
    text = (folder / f"timing_pair{label}.txt").read_text(encoding="utf-8")
    return {name: float(value) for name, value in (line.split() for line in text.splitlines())}


def test_the_differences_decide_a_sign_off(tmp_path: Path) -> None:
    """Meet the hold time without differences, and miss it with them in every corner."""
    pdk, design = _flow(tmp_path)
    slow_data = OCVConfig(data_cell_early=0.1, data_net_early=0.1)
    corners = [
        PVTCorner(CornerType.TT, temperature_c=25.0, voltage_v=1.8),
        PVTCorner(CornerType.TT, temperature_c=85.0, voltage_v=1.8),
    ]
    # The inputs have checks of their own; here only the path between the registers counts
    with open(tmp_path / "constraints.sdc", "a", encoding="utf-8") as constraints:
        constraints.write("set_input_delay -min 1 -clock clk [get_ports {a rst_n}]\n")

    met = _run(tmp_path, SignoffGenerator.generate_sta_script(pdk, design))
    assert met.returncode == 0, met.stdout[-2000:]
    missed = _run(tmp_path, SignoffGenerator.generate_sta_script(pdk, design, slow_data))
    assert missed.returncode != 0
    expected = _slacks(slow_data)["min"]
    assert expected < 0
    assert _verdict(tmp_path)["hold_worst_slack_ns"] == pytest.approx(expected, abs=1e-6)

    ended = _run(tmp_path, MultiCornerAnalysis.generate(pdk, design, corners, slow_data))
    assert ended.returncode != 0
    for corner in corners:
        measured = _verdict(tmp_path, f"_{corner.label}")
        assert measured["hold_worst_slack_ns"] == pytest.approx(expected, abs=1e-6)
