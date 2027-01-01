# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that OpenSTA runs the constraints and the timing verdict
"""OpenSTA reads the generated constraints, and the verdict is compared with slacks by hand.

Every delay of the library is fixed, so each expected number is a short sum. The clock has a
period of 2 ns and an uncertainty of 0.2 ns; inputs arrive after 0.5 ns and outputs are due
0.5 ns before the edge.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    ASICFlowGenerator,
    CornerType,
    DesignParams,
    MultiCornerAnalysis,
    PDKConfig,
    PDKType,
    PVTCorner,
    SignoffGenerator,
)
from tests.test_asic_flow.cell_library import extracted_wires, timed_library
from tools.host_limits import time_limit

pytestmark = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("sta", "make")), reason="OpenSTA and make are required"
)

#: The reset clears two registers, gates the input of the second and leaves on an output.
TRIAL = """\
module trial (clk, rst_n, a, q, y, zero);
  input clk, rst_n, a;
  output q, y, zero;
  wire first, gated;
  dfrtp_1 first_reg (.CLK(clk), .D(a), .RESET_B(rst_n), .Q(first));
  and2_1 gate (.A(first), .B(rst_n), .X(gated));
  dfrtp_1 second_reg (.CLK(clk), .D(gated), .RESET_B(rst_n), .Q(q));
  buf_1 through (.A(rst_n), .X(y));
  conb_1 tie (.LO(zero));
endmodule
"""
#: The driver of each net and the pins that it reaches.
WIRES = {
    "clk": ("clk", "first_reg:CLK", "second_reg:CLK"),
    "rst_n": ("rst_n", "first_reg:RESET_B", "second_reg:RESET_B", "gate:B", "through:A"),
    "a": ("a", "first_reg:D"),
    "first": ("first_reg:Q", "gate:A"),
    "gated": ("gate:X", "second_reg:D"),
    "q": ("second_reg:Q", "q"),
    "y": ("through:X", "y"),
    "zero": ("tie:LO", "zero"),
}
#: The six endpoints: both D pins, both reset pins and the outputs q and y.
ENDPOINTS = 6


def _wires(nets: dict[str, tuple[str, ...]], resistance_ohm: float = 0.0) -> str:
    """Write the wires of ``trial``, all with the same resistance."""
    return extracted_wires("trial", nets, dict.fromkeys(nets, resistance_ohm))


def _flow(
    folder: Path,
    *,
    release: tuple[float, float] | None = None,
    netlist: str = TRIAL,
    wires: str = _wires(WIRES),
    more_constraints: str = "",
    library: str = "small.lib",
    reset: str = "rst_n",
) -> tuple[PDKConfig, DesignParams]:
    """Write the netlist, its library and the flow of ``trial`` into a folder."""
    pdk = replace(PDKConfig.from_pdk_type(PDKType.CUSTOM), liberty_file=library)
    design = DesignParams(
        top_module="trial",
        target_frequency_mhz=500.0,
        reset_name=reset,
        reset_active_low=reset.endswith("_n"),
        reset_release_ns=release,
        hold_uncertainty_ns=0.2,
    )
    for name, text in ASICFlowGenerator().generate(pdk, design).to_dict().items():
        (folder / name).write_text(text, encoding="utf-8")
    with (folder / "constraints.sdc").open("a", encoding="utf-8") as constraints:
        constraints.write(more_constraints)
    (folder / "small.lib").write_text(timed_library(), encoding="utf-8")
    (folder / "trial_final.v").write_text(netlist, encoding="utf-8")
    (folder / "trial_final.spef").write_text(wires, encoding="utf-8")
    return pdk, design


def _sign_off(folder: Path, **environment: str) -> subprocess.CompletedProcess[str]:
    """Run only the timing step of the Makefile, as after a finished layout."""
    inherited = {name: value for name, value in os.environ.items() if name != "PDK_ROOT"}
    return subprocess.run(
        ["make", "sta", "-o", "pnr"],
        cwd=folder,
        env=inherited | environment,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )


def _measured(folder: Path, name: str = "timing_trial.txt") -> dict[str, float]:
    """Return the values that the script measured."""
    lines = (folder / name).read_text(encoding="utf-8").splitlines()
    return {key: float(value) for key, value in (line.split() for line in lines)}


@pytest.mark.parametrize(
    ("release", "setup", "hold"),
    [
        # Setup through the buffer to y: 2 - 0.2 - 0.5 - 0.5 - 0.2.
        # Removal at both registers: 0.5 - 0.2 - 0.25.
        pytest.param(None, (0.6, 0.0), (0.05, 0.0), id="as any input"),
        # Setup as above, because the start of the reset keeps the budget of an input.
        # Removal at both registers: 0.1 - 0.2 - 0.25.
        pytest.param((0.1, 0.1), (0.6, 0.0), (-0.35, -0.7), id="early"),
        # To y: 2 - 0.2 - 0.5 - 1.9 - 0.2. The sum adds the gate, 2 - 0.2 - 0.1 - 1.9 - 0.2,
        # and twice the recovery, 2 - 0.2 - 0.15 - 1.9.
        # Hold of the input a: 0.5 - 0.2 - 0.05, and the same for the gate after a register.
        pytest.param((1.9, 1.9), (-0.8, -1.7), (0.25, 0.0), id="late"),
        # Both faults at once: each side keeps its own numbers.
        pytest.param((0.1, 1.9), (-0.8, -1.7), (-0.35, -0.7), id="anywhere"),
    ],
)
def test_the_release_of_the_reset_is_judged_on_both_sides(
    tmp_path: Path,
    release: tuple[float, float] | None,
    setup: tuple[float, float],
    hold: tuple[float, float],
) -> None:
    """Measure the slacks that follow from the delays, and pass only when all are met."""
    _, design = _flow(tmp_path, release=release)

    ended = _sign_off(tmp_path)

    measured = _measured(tmp_path)
    assert measured == {
        "setup_worst_slack_ns": pytest.approx(setup[0], abs=1e-6),
        "setup_total_negative_slack_ns": pytest.approx(setup[1], abs=1e-6),
        "hold_worst_slack_ns": pytest.approx(hold[0], abs=1e-6),
        "hold_total_negative_slack_ns": pytest.approx(hold[1], abs=1e-6),
        "drivers_without_wires": 0.0,
        "constraints_complete": 1.0,
        "checked_endpoints": ENDPOINTS,
        "unchecked_endpoints": 0.0,
        "limit_violations": 0.0,
    }
    met = min(*setup, *hold) >= 0.0
    assert (ended.returncode == 0) is met, ended.stdout[-2000:]
    assert "Warning" not in ended.stdout
    report = (tmp_path / "timing_trial.txt").read_text(encoding="utf-8")
    judged = SignoffGenerator.evaluate_timing_report(report, design.clock_period_ns)
    assert judged.passed is met
    assert judged.metric == pytest.approx(min(setup[0], hold[0]), abs=1e-6)


def test_an_active_high_reset_is_released_by_its_falling_edge(tmp_path: Path) -> None:
    """Judge the removal with the window, and the start of the reset with the budget of an input."""
    netlist = (
        "module trial (clk, rst, a, q, y);\n  input clk, rst, a;\n  output q, y;\n  wire rst_n;\n"
        "  inv_1 level (.A(rst), .X(rst_n));\n  buf_1 through (.A(rst), .X(y));\n"
        "  dfrtp_1 only_reg (.CLK(clk), .D(a), .RESET_B(rst_n), .Q(q));\nendmodule\n"
    )
    wires = {
        "clk": ("clk", "only_reg:CLK"),
        "rst": ("rst", "level:A", "through:A"),
        "rst_n": ("level:X", "only_reg:RESET_B"),
        "a": ("a", "only_reg:D"),
        "q": ("only_reg:Q", "q"),
        "y": ("through:X", "y"),
    }
    _flow(tmp_path, netlist=netlist, wires=_wires(wires), release=(0.1, 0.1), reset="rst")

    ended = _sign_off(tmp_path)

    measured = _measured(tmp_path)
    # Removal after the gate: 0.1 + 0.2 - 0.2 - 0.25. The start reaches y: 2 - 0.2 - 0.5 - 0.5 - 0.2.
    assert measured["hold_worst_slack_ns"] == pytest.approx(-0.15, abs=1e-6)
    assert measured["hold_total_negative_slack_ns"] == pytest.approx(-0.15, abs=1e-6)
    assert measured["setup_worst_slack_ns"] == pytest.approx(0.6, abs=1e-6)
    assert (measured["checked_endpoints"], measured["unchecked_endpoints"]) == (4.0, 0.0)
    assert ended.returncode != 0


@pytest.mark.parametrize(
    ("constraint", "missing"),
    [
        # Two reset pins and the output y lose both sides.
        pytest.param("set_false_path -from [get_ports rst_n]\n", 6, id="release of the reset"),
        pytest.param("set_false_path -hold -to [get_pins gate/A]\n", 0, id="another path stays"),
        pytest.param("set_false_path -hold -to [get_ports q]\n", 1, id="one side of an output"),
        pytest.param("set_false_path -to [get_pins first_reg/D]\n", 2, id="a register"),
    ],
)
def test_a_path_that_a_constraint_cuts_is_not_met(
    tmp_path: Path, constraint: str, missing: int
) -> None:
    """Count the endpoints whose checks are gone, although every slack left is met."""
    _, design = _flow(tmp_path, more_constraints=constraint)

    ended = _sign_off(tmp_path)

    measured = _measured(tmp_path)
    assert measured["unchecked_endpoints"] == missing
    assert min(measured["setup_worst_slack_ns"], measured["hold_worst_slack_ns"]) >= 0.0
    assert ended.stdout.count("No check for the") == missing
    assert (ended.returncode == 0) is (missing == 0)
    report = (tmp_path / "timing_trial.txt").read_text(encoding="utf-8")
    assert SignoffGenerator.evaluate_timing_report(report, 2.0).passed is (missing == 0)


def test_a_reset_without_a_check_in_the_library_is_not_met(tmp_path: Path) -> None:
    """Count both sides of both reset pins when the library says nothing about their release."""
    _flow(tmp_path)
    (tmp_path / "small.lib").write_text(timed_library(reset_checks=False), encoding="utf-8")

    ended = _sign_off(tmp_path)

    assert _measured(tmp_path)["unchecked_endpoints"] == 4.0
    assert ended.returncode != 0


def test_an_input_without_a_window_is_not_met(tmp_path: Path) -> None:
    """Refuse an input without a time, although another input reaches the same endpoint."""
    netlist = TRIAL.replace("(clk,", "(clk, b,").replace(
        "  wire", "  input b;\n  wire joined;\n  wire"
    )
    netlist = netlist.replace(".D(a)", ".D(joined)")
    netlist = netlist.replace("  buf_1", "  and2_1 both (.A(a), .B(b), .X(joined));\n  buf_1")
    joined = {"a": ("a", "both:A"), "b": ("b", "both:B"), "joined": ("both:X", "first_reg:D")}
    _flow(tmp_path, netlist=netlist, wires=_wires(WIRES | joined))
    complete = _sign_off(tmp_path)
    with (tmp_path / "constraints.sdc").open("a", encoding="utf-8") as constraints:
        constraints.write("unset_input_delay -clock clk [get_ports b]\n")

    ended = _sign_off(tmp_path)

    assert complete.returncode == 0, complete.stdout[-2000:]
    measured = _measured(tmp_path)
    assert (measured["unchecked_endpoints"], measured["constraints_complete"]) == (0.0, 0.0)
    assert ended.returncode != 0


def test_a_load_over_its_limit_is_not_met(tmp_path: Path) -> None:
    """Count the clock and the reset, which reach several pins, although every slack is met."""
    _flow(tmp_path, more_constraints="set_max_capacitance 1.5 [current_design]\n")

    ended = _sign_off(tmp_path)

    measured = _measured(tmp_path)
    assert measured["limit_violations"] == 2.0
    assert measured["setup_worst_slack_ns"] >= 0.0
    assert ended.returncode != 0


def test_a_design_without_endpoints_is_not_met(tmp_path: Path) -> None:
    """Refuse a netlist in which nothing is checked."""
    unused = (
        "module trial (clk, a);\n  input clk, a;\n  wire left;\n"
        "  buf_1 gate (.A(a), .X(left));\nendmodule\n"
    )
    _flow(tmp_path, netlist=unused, wires=_wires({"a": ("a", "gate:A")}))

    ended = _sign_off(tmp_path)

    measured = _measured(tmp_path)
    assert (measured["checked_endpoints"], measured["drivers_without_wires"]) == (0.0, 0.0)
    assert measured["constraints_complete"] == 1.0
    assert ended.returncode != 0


def test_the_wires_delay_the_signal(tmp_path: Path) -> None:
    """Lose the time that a load of 1 pF needs behind 100 ohms, once before and once after y."""
    _flow(tmp_path)
    assert _sign_off(tmp_path).returncode == 0
    without = _measured(tmp_path)["setup_worst_slack_ns"]
    _flow(tmp_path, wires=_wires(WIRES, resistance_ohm=100.0))

    _sign_off(tmp_path)

    # The time constant is 0.1 ns, and half of the swing needs 0.069 ns of it.
    assert 0.1 < without - _measured(tmp_path)["setup_worst_slack_ns"] < 0.25


@pytest.mark.parametrize(
    "left_out",
    [("first",), ("first", "gated"), ("rst_n:through:A",)],
    ids=["a net", "two nets", "a branch"],
)
def test_a_wire_without_values_is_not_met(tmp_path: Path, left_out: tuple[str, ...]) -> None:
    """Count the drivers whose wires the extraction did not describe in full."""
    wires = {net: pins for net, pins in WIRES.items() if net not in left_out}
    if "rst_n:through:A" in left_out:
        wires["rst_n"] = wires["rst_n"][:-1]
    _flow(tmp_path, wires=_wires(wires))

    ended = _sign_off(tmp_path)

    assert _measured(tmp_path)["drivers_without_wires"] == len(left_out)
    assert ended.stdout.count("No values for the wires of") == len(left_out)
    assert ended.returncode != 0


def test_an_unused_output_needs_no_wire(tmp_path: Path) -> None:
    """Accept an input and a gate that lead nowhere, whatever characters their names have."""
    spare = TRIAL.replace("(clk,", "(spare, clk,").replace("  wire", "  input [1:0] spare;\n  wire")
    spare = spare.replace("endmodule", "  buf_1 \\u1/left.x[2] (.A(spare[0]));\nendmodule")
    wires = _wires(WIRES | {"spare[0]": ("spare[0]", "u1\\/left.x\\[2\\]:A")})
    _flow(tmp_path, netlist=spare, wires=wires)

    ended = _sign_off(tmp_path)

    assert _measured(tmp_path)["drivers_without_wires"] == 0.0, ended.stdout[-2000:]
    assert ended.returncode == 0


@pytest.mark.parametrize("missing", ["trial_final.v", "trial_final.spef", "constraints.sdc"])
def test_a_run_that_breaks_off_leaves_no_older_verdict(tmp_path: Path, missing: str) -> None:
    """Remove the report of the last run before anything can fail."""
    _flow(tmp_path)
    assert _sign_off(tmp_path).returncode == 0
    assert (tmp_path / "timing_trial.txt").is_file()
    (tmp_path / missing).unlink()

    ended = _sign_off(tmp_path)

    assert ended.returncode != 0
    assert not (tmp_path / "timing_trial.txt").exists()


def test_the_process_is_found_through_the_environment(tmp_path: Path) -> None:
    """Complete ``$PDK_ROOT`` where the script runs, and fail when it is not set."""
    _flow(tmp_path, library="$PDK_ROOT/small.lib")

    assert _sign_off(tmp_path).returncode != 0
    assert _sign_off(tmp_path, PDK_ROOT=str(tmp_path)).returncode == 0


@pytest.mark.parametrize(("slow_gate", "met"), [("0.4", True), ("1.0", False)])
def test_every_corner_is_judged_with_its_own_library(
    tmp_path: Path, slow_gate: str, met: bool
) -> None:
    """Give each corner its own numbers and fail when one of them is not met."""
    pdk, design = _flow(tmp_path)
    slow = PVTCorner(CornerType.SS, 100.0, 1.6, "_ss_1v60")
    fast = PVTCorner(CornerType.FF, -40.0, 1.95, "_ff_1v95")
    for suffix, gate in (("_ss_1v60", slow_gate), ("_ff_1v95", "0.1")):
        (tmp_path / f"small{suffix}.lib").write_text(
            timed_library(f"small{suffix}", gate=gate), encoding="utf-8"
        )
    corners = replace(pdk, liberty_file="small_tt_1v80.lib", nominal_liberty_suffix="_tt_1v80")
    script = MultiCornerAnalysis.generate(corners, design, [slow, fast])
    (tmp_path / "corners.tcl").write_text(script, encoding="utf-8")

    ended = subprocess.run(
        ["sta", "-exit", "corners.tcl"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )

    # To y: 2 - 0.2 - 0.5 - 0.5 less the gate of the corner.
    for corner, delay in ((slow, float(slow_gate)), (fast, 0.1)):
        measured = _measured(tmp_path, f"timing_trial_{corner.label}.txt")
        assert measured["setup_worst_slack_ns"] == pytest.approx(0.8 - delay, abs=1e-6)
    assert (ended.returncode == 0) is met, ended.stdout[-2000:]
