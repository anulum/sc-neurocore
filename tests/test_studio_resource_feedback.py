# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Resource and timing feedback on a real FPGA flow

"""Judge emitted graphs by real Yosys and nextpnr-ice40 runs, and every verdict branch.

A tool that hangs, fails or answers in another form is a program in a folder of
the test: it stands before the installed tool on ``PATH`` and hands every other
call on to it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.engine_requirement import require_engine
from tools.host_limits import time_limit

require_engine()

from sc_neurocore_engine.ir import ScGraph, ScGraphBuilder  # noqa: E402
from sc_neurocore.studio import resource_feedback as feedback  # noqa: E402
from sc_neurocore.studio import synthesis  # noqa: E402
from tests.test_ir_sv_target_report import (  # noqa: E402
    MEASUREMENTS,
    _dense,
    _dense_with_ports,
    _graph,
)


def _tools_reason() -> str | None:
    """Return why the real-flow tests cannot run here, or None when they can."""
    yosys, nextpnr = shutil.which("yosys"), shutil.which("nextpnr-ice40")
    if yosys is None or nextpnr is None:
        return "yosys and nextpnr-ice40 are not both on PATH"
    if feedback.CALIBRATION_TOOLCHAIN["yosys"] not in feedback._version(yosys, TOOL_TIMEOUT_S):
        return "the yosys on PATH is not the calibration's Yosys 0.70"
    return None


#: What stops a tool that hangs. The library has no default, since only the caller
#: knows the host that runs the tools.
TOOL_TIMEOUT_S = time_limit(900.0)

REASON = _tools_reason()
if REASON is not None and os.environ.get("SC_NEUROCORE_REQUIRE_FPGA_TOOLS") == "1":
    raise RuntimeError(f"the FPGA resource-check job requires its tools: {REASON}")
real_flow = pytest.mark.skipif(
    REASON is not None, reason=f"{REASON}; the resource-check CI job runs these"
)

#: The tools one resource check starts, in any version.
_TOOLS = ("yosys", "nextpnr-ice40", "iverilog")

any_flow = pytest.mark.skipif(
    any(shutil.which(name) is None for name in _TOOLS),
    reason="yosys, nextpnr-ice40 and iverilog are not all on PATH; the resource-check CI job runs these",
)

#: A tool that waits for something that never comes.
_HANGS = "exec /bin/sleep 86400"


def _put_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, script: str) -> None:
    """Place a shell script before the installed tool of the same name on ``PATH``.

    Parameters
    ----------
    tmp_path : Path
        The directory of the test, which receives the folder of tools.
    monkeypatch : pytest.MonkeyPatch
        Restores ``PATH`` after the test.
    name : str
        The tool's name.
    script : str
        The body of the script; ``@TOOL@`` stands for the installed tool.
    """
    folder = tmp_path / "tools"
    folder.mkdir(exist_ok=True)
    installed = shutil.which(name)
    assert installed is not None
    program = folder / name
    program.write_text(f"#!/bin/sh\n{script.replace('@TOOL@', installed)}\n", encoding="utf-8")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")


def _negation() -> ScGraph:
    """Build a graph small enough that each tool needs about a second for it."""
    builder = ScGraphBuilder("small_negation")
    a = builder.input("a", "i8")
    builder.output("result", builder.word_binary("sub", builder.constant_i64(0, "i8"), a, "i8"))
    return builder.build()


class _LoweredEstimate:
    """A real graph whose emitted report claims a smaller bound than the engine's."""

    def __init__(self, graph: ScGraph, logic_cells: int) -> None:
        self._graph = graph
        self._logic_cells = logic_cells

    @property
    def name(self) -> str:
        name: str = self._graph.name
        return name

    def emit_sv_with_report(self, target: str, clock_mhz: int) -> tuple[str, Mapping[str, Any]]:
        verilog, report = self._graph.emit_sv_with_report(target, clock_mhz)
        return verilog, {**report, "logic_cells_estimated": self._logic_cells}


def _verdicts(result: Mapping[str, Any]) -> dict[str, str]:
    return {check["name"]: check["verdict"] for check in result["checks"]}


def _calibrated(logic_cells: int = 100, path_ns: float = 50.0) -> dict[str, Any]:
    return {
        "static_estimate": True,
        "logic_cells_estimated": logic_cells,
        "critical_path_estimate_ns": path_ns,
    }


@pytest.mark.parametrize(
    ("verdicts", "expected"),
    [
        (["pass", "pass"], "pass"),
        (["pass", "violation", "undetermined"], "violation"),
        (["pass", "undetermined"], "undetermined"),
        ([], "undetermined"),
    ],
)
def test_overall_verdict_prefers_violation_then_undetermined(
    verdicts: list[str], expected: str
) -> None:
    """A violation wins; undetermined is never a pass; no check is undetermined."""
    checks = [{"name": f"c{i}", "verdict": v, "detail": ""} for i, v in enumerate(verdicts)]
    assert feedback.overall_verdict(checks) == expected


def test_io_fits_up_to_the_package_pins_and_one_more_violates() -> None:
    """39 port bits fit the SG48; 40 do not."""
    assert feedback.io_check(feedback.ICE40_UP5K_SG48_IO_PINS)["verdict"] == "pass"
    assert feedback.io_check(feedback.ICE40_UP5K_SG48_IO_PINS + 1)["verdict"] == "violation"


def test_a_core_above_the_device_violates_and_a_harness_overflow_is_undetermined() -> None:
    """Only the core's own size decides capacity; a fitting core in an overflowing harness is not judged."""
    cells = feedback.ICE40_UP5K_LOGIC_CELLS
    assert feedback.capacity_check(cells + 1, cells + 200)["verdict"] == "violation"
    fits = feedback.capacity_check(cells, cells + 200)
    assert fits["verdict"] == "undetermined" and "five-pin harness (5480)" in fits["detail"]


def test_timing_is_met_at_the_constraint_and_missed_just_below_or_on_any_clock() -> None:
    """Every clock must reach its constraint; no clocks is no verdict."""
    assert feedback.timing_met({"clk": {"achieved": 12.0, "constraint": 12.0}}) is True
    assert feedback.timing_met({"clk": {"achieved": 11.99, "constraint": 12.0}}) is False
    two = {"a": {"achieved": 30.0, "constraint": 12.0}, "b": {"achieved": 10.0, "constraint": 12.0}}
    assert feedback.timing_met(two) is False
    assert feedback.timing_met({}) is None


def test_estimate_check_boundary_is_inclusive_and_one_above_violates() -> None:
    """Equal to the bound passes, one cell or one path step above violates."""
    at_bound = {"clk": {"achieved": 20.0, "constraint": 12.0}}
    assert (
        feedback._estimate_check(_calibrated(100, 50.0), 100, at_bound, True)["verdict"] == "pass"
    )
    assert (
        feedback._estimate_check(_calibrated(100, 50.0), 101, at_bound, True)["verdict"]
        == "violation"
    )
    slower = {"clk": {"achieved": 19.9, "constraint": 12.0}}
    check = feedback._estimate_check(_calibrated(100, 50.0), 100, slower, True)
    assert check["verdict"] == "violation" and "critical path" in check["detail"]


def test_estimate_check_judges_the_slowest_clock() -> None:
    """Every clock counts: one slow clock exceeds the path bound."""
    clocks = {
        "a": {"achieved": 40.0, "constraint": 12.0},
        "b": {"achieved": 15.0, "constraint": 12.0},
    }
    assert (
        feedback._estimate_check(_calibrated(10_000, 50.0), 1, clocks, True)["verdict"]
        == "violation"
    )


def test_estimate_check_is_undetermined_on_a_toolchain_mismatch_or_missing_numbers() -> None:
    """Another toolchain or a missing routed size never passes the comparison."""
    clocks = {"clk": {"achieved": 30.0, "constraint": 12.0}}
    mismatch = feedback._estimate_check(_calibrated(), 10, clocks, False)
    assert mismatch == {
        "name": "estimate",
        "verdict": "undetermined",
        "detail": "calibration toolchain mismatch",
    }
    assert feedback._estimate_check(_calibrated(), None, clocks, True)["verdict"] == "undetermined"
    assert feedback._estimate_check(_calibrated(), 10, {}, True)["verdict"] == "undetermined"


def test_harness_shifts_every_data_bit_and_keeps_clock_and_reset() -> None:
    """Five pins drive all core inputs and observe all core outputs."""
    ports = {
        "clk": {"direction": "input", "bits": [2]},
        "rst_n": {"direction": "input", "bits": [3]},
        "a": {"direction": "input", "bits": [4, 5, 6]},
        "b": {"direction": "input", "bits": [7]},
        "y": {"direction": "output", "bits": [8, 9]},
    }
    harness, stub, input_bits, output_bits = feedback.out_of_context_harness("core", ports)
    assert (input_bits, output_bits) == (4, 2)
    assert (
        ".a(in_sr[2:0])" in harness
        and ".b(in_sr[3:3])" in harness
        and ".y(core_out[1:0])" in harness
    )
    assert ".clk(clk)" in harness and ".rst_n(rst_n)" in harness
    assert (
        "module sc_ooc_harness(input wire clk, input wire rst_n, input wire sin, input wire load"
        in harness
    )
    assert stub.startswith("module core(") and "output wire [1:0] y" in stub


def test_only_transitively_instanced_primitives_are_appended() -> None:
    """A dense layer pulls its primitives in; an unused primitive stays out."""
    verilog, _ = _dense(2, 2).emit_sv_with_report("ice40:UP5K", 12)
    source = feedback.with_instanced_primitives(verilog)
    for module in (
        "sc_dense_matrix_layer",
        "sc_bitstream_encoder",
        "sc_lif_neuron",
        "sc_dotproduct_to_current",
    ):
        assert f"module {module}" in source
    assert "module sc_firing_rate_bank" not in source


def test_unsupported_target_and_clock_are_refused() -> None:
    """Only the calibrated device and a positive clock are accepted."""
    with pytest.raises(ValueError, match="resource feedback supports"):
        feedback.run_resource_feedback(
            _dense(2, 2), clock_mhz=12, target="ecp5", timeout_seconds=TOOL_TIMEOUT_S
        )
    with pytest.raises(ValueError, match="clock_mhz must be positive"):
        feedback.run_resource_feedback(_dense(2, 2), clock_mhz=0, timeout_seconds=TOOL_TIMEOUT_S)


def _netlist(cells: dict[str, Any], output: int) -> str:
    """Write an iCE40 netlist whose inputs are nets 2 and 3."""
    ports = {
        "a": {"direction": "input", "bits": [2]},
        "b": {"direction": "input", "bits": [3]},
        "y": {"direction": "output", "bits": [output]},
    }
    top = {"attributes": {"top": "1"}, "ports": ports, "cells": cells, "netnames": {}}
    return json.dumps({"creator": "test", "modules": {"top": top}})


def _cell(kind: str, inputs: Mapping[str, int | str], outputs: Mapping[str, int]) -> dict[str, Any]:
    """Describe one primitive of a netlist by the nets on its pins."""
    directions = {**dict.fromkeys(inputs, "input"), **dict.fromkeys(outputs, "output")}
    return {
        "hide_name": 0,
        "type": kind,
        "parameters": {"LUT_INIT": "0110100110010110"} if kind == "SB_LUT4" else {},
        "attributes": {},
        "port_directions": directions,
        "connections": {pin: [net] for pin, net in {**inputs, **outputs}.items()},
    }


def _adders(count: int, bits: int) -> str:
    """Write ``count`` separate adders of ``bits`` bits, each with its own carry chain."""
    cells: dict[str, Any] = {}
    net = 9
    for adder in range(count):
        carry: int | str = "0"
        for bit in range(bits):
            net += 2
            operands: dict[str, int | str] = {"I0": 2, "I1": 3, "CI": carry}
            cells[f"carry_{adder}_{bit}"] = _cell("SB_CARRY", operands, {"CO": net})
            terms: dict[str, int | str] = {"I0": "0", "I1": 2, "I2": 3, "I3": carry}
            cells[f"sum_{adder}_{bit}"] = _cell("SB_LUT4", terms, {"O": net + 1})
            carry = net
    return _netlist(cells, net + 1)


def _buffers(count: int, **others: dict[str, Any]) -> str:
    """Write a chain of ``count`` lookup tables, and other cells beside it."""
    cells: dict[str, Any] = dict(others)
    for place in range(count):
        source = 2 if place == 0 else place + 9
        terms: dict[str, int | str] = {"I0": source, "I1": "0", "I2": "0", "I3": "0"}
        cells[f"buffer_{place}"] = _cell("SB_LUT4", terms, {"O": place + 10})
    return _netlist(cells, count + 9)


@any_flow
@pytest.mark.parametrize(
    ("netlist", "line", "error"),
    [
        # 800 adders of 5 bits take 5602 logic cells: placement starts and finds no room to grow.
        (
            _adders(800, 5),
            "ERROR: Failed to expand region",
            "the design needs more logic than the device has",
        ),
        (
            _buffers(6000),
            "no BELs remaining to implement cell type 'ICESTORM_LC'",
            "the design needs more logic than the device has",
        ),
        # Yosys 0.70 leaves such debug cells in a flattened netlist: not a capacity failure.
        (
            _buffers(2, scope=_cell("$scopeinfo", {}, {})),
            "no BELs remaining to implement cell type '$scopeinfo'",
            None,
        ),
    ],
    ids=["no-room-to-grow", "no-cell-left", "debug-cell"],
)
def test_studio_pnr_names_a_capacity_failure_and_no_other(
    netlist: str, line: str, error: str | None, tmp_path: Path
) -> None:
    """The router's own lines are named only when they mean too little logic."""
    source = tmp_path / "design.json"
    source.write_text(netlist, encoding="utf-8")
    result = synthesis.run_pnr(str(source), "ice40", output_dir=tmp_path)
    assert result["success"] is False
    assert line in result["log_excerpt"]
    assert result.get("error") == error


def test_missing_tools_are_undetermined(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """Without Yosys and nextpnr on PATH the run is undetermined, never a pass."""
    monkeypatch.setenv("PATH", str(tmp_path))
    result = feedback.run_resource_feedback(
        _dense(2, 2), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert result["verdict"] == "undetermined"
    assert _verdicts(result) == {"toolchain": "undetermined"}


@real_flow
def test_a_small_dense_layer_passes_every_check_within_its_estimate() -> None:
    """2x2 dense: ports fit SG48, logic and 12 MHz timing hold, within the bound."""
    result = feedback.run_resource_feedback(
        _dense(2, 2), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert _verdicts(result) == {
        "io_fits_package": "pass",
        "logic_fits_device": "pass",
        "timing": "pass",
        "estimate": "pass",
    }
    assert result["verdict"] == "pass"
    assert "$scopeinfo" not in result["synthesis"]["cells"]
    assert 0 < result["core_logic_cells"] <= result["estimate"]["logic_cells_estimated"]


@real_flow
def test_a_layer_above_the_device_capacity_is_a_logic_violation() -> None:
    """12x8 dense needs more logic cells than the UP5K has."""
    result = feedback.run_resource_feedback(
        _dense(12, 8), clock_mhz=12, timeout_seconds=2 * TOOL_TIMEOUT_S
    )
    assert _verdicts(result)["logic_fits_device"] == "violation"
    assert result["verdict"] == "violation"


@real_flow
def test_a_clock_above_the_measured_fmax_is_a_timing_violation() -> None:
    """4x3 dense routes near 26 MHz, so 100 MHz misses timing but not the estimate."""
    result = feedback.run_resource_feedback(
        _dense(4, 3), clock_mhz=100, timeout_seconds=TOOL_TIMEOUT_S
    )
    verdicts = _verdicts(result)
    assert verdicts["timing"] == "violation"
    assert verdicts["estimate"] == "pass"
    assert result["verdict"] == "violation"


@real_flow
def test_a_real_run_above_a_lowered_estimate_is_an_estimate_violation() -> None:
    """The comparison fails when the routed core exceeds the estimate it is given."""
    result = feedback.run_resource_feedback(
        _LoweredEstimate(_dense(2, 2), 10), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    verdicts = _verdicts(result)
    assert verdicts["estimate"] == "violation"
    assert verdicts["logic_fits_device"] == "pass"


@real_flow
def test_word_subtraction_with_left_immediate_passes_the_estimate_check() -> None:
    """The placed circuit for zero minus a word stays within the calibrated bound."""
    builder = ScGraphBuilder("word_negation")
    a = builder.input("a", "i8")
    zero = builder.constant_i64(0, "i8")
    builder.output("result", builder.word_binary("sub", zero, a, "i8"))
    result = feedback.run_resource_feedback(
        builder.build(), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert result["verdict"] == "pass"
    assert _verdicts(result)["estimate"] == "pass"
    assert 0 < result["core_logic_cells"] <= result["estimate"]["logic_cells_estimated"]


@real_flow
def test_a_word_graph_is_judged_by_its_routed_result_alone() -> None:
    """No static estimate: no estimate check, and the report says why."""
    builder = ScGraphBuilder("word_mul")
    a = builder.input("a", "i16")
    builder.output("product", builder.word_binary("mul", a, a, "i16"))
    result = feedback.run_resource_feedback(
        builder.build(), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert "estimate" not in _verdicts(result)
    assert result["estimate_comparison"].startswith("not applicable: word-level operations")
    assert result["verdict"] == "pass"


@real_flow
def test_a_toolchain_other_than_the_calibration_makes_the_comparison_undetermined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real run under a toolchain with another version cannot pass the estimate check."""
    another = 'case "$1" in -V) echo "Yosys 9.99"; exit 0 ;; esac\nexec @TOOL@ "$@"'
    _put_before(tmp_path, monkeypatch, "yosys", another)
    result = feedback.run_resource_feedback(
        _dense(2, 2), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert result["toolchain"]["yosys"] == "Yosys 9.99"
    assert result["place_and_route"]["success"] is True
    assert _verdicts(result)["estimate"] == "undetermined"
    assert result["verdict"] == "undetermined"


@real_flow
def test_the_core_logic_cell_rule_reproduces_a_recorded_design() -> None:
    """Routed cells minus harness flip-flops equal the recorded core of the same design."""
    record = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))
    design = next(d for d in record["designs"] if d["name"] == "fit_dense_2x2_w12")
    result = feedback.run_resource_feedback(
        _graph(design), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert result["core_logic_cells"] == design["core_logic_cells"]
    harness = result["harness"]
    assert harness["logic_cells"] == harness["input_bits"] + harness["output_bits"]


@real_flow
def test_weights_that_quantise_to_zero_only_remove_logic() -> None:
    """Below 1/256 a rate weight is code 0 and costs nothing; every non-zero code costs the same."""

    def core(weight: float) -> int:
        graph = _dense(2, 2, 12, [weight] * 4)
        result = feedback.run_resource_feedback(graph, clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S)
        cells = result["core_logic_cells"]
        assert isinstance(cells, int)
        return cells

    zero, below_one_code, one_code, full = core(0.0), core(0.99 / 256), core(1 / 256), core(1.0)
    one_weight = feedback.run_resource_feedback(
        _dense(2, 2, 12, [0.7, 0.0, 0.0, 0.0]), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )["core_logic_cells"]
    assert zero == below_one_code < one_weight < one_code == full


@real_flow
def test_a_fitting_core_whose_harness_overflows_is_undetermined_with_its_size() -> None:
    """Report the 5224-cell iCE40 core even when its 5420-cell harness cannot route.

    Its ports exceed the SG48 pins, so the overall verdict is that I/O violation.
    """
    record = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))
    design = next(d for d in record["designs"] if d["name"] == "fit_dense_12x4_w12")
    result = feedback.run_resource_feedback(
        _graph(design), clock_mhz=12, timeout_seconds=2 * TOOL_TIMEOUT_S
    )
    # The earlier measurement used the generic Dense primitive.
    assert design["packed_core_logic_cells"] == 5208
    assert result["core_logic_cells"] == 5224
    assert result["harness"]["logic_cells"] == 196
    assert result["place_and_route"]["success"] is False
    assert _verdicts(result) == {
        "io_fits_package": "violation",
        "logic_fits_device": "undetermined",
    }
    assert result["verdict"] == "violation"


@any_flow
def test_a_synthesis_that_hangs_is_undetermined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Yosys gives its version and then never ends; the check stops it and says so."""
    script = f'case "$1" in -V) echo "Yosys 0.70"; exit 0 ;; esac\n{_HANGS}'
    _put_before(tmp_path, monkeypatch, "yosys", script)
    result = feedback.run_resource_feedback(
        _negation(),
        clock_mhz=12,
        timeout_seconds=5.0,  # expires: the tool never ends
    )
    assert result["checks"][-1] == {
        "name": "synthesis",
        "verdict": "undetermined",
        "detail": "yosys exceeded 5.0 s",
    }
    assert result["verdict"] == "undetermined"


@real_flow
def test_a_router_that_hangs_is_undetermined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three Yosys runs are real; the router gives its version and then never ends."""
    script = f'case "$1" in --version) exec @TOOL@ --version ;; esac\n{_HANGS}'
    _put_before(tmp_path, monkeypatch, "nextpnr-ice40", script)
    limit = time_limit(20.0)
    result = feedback.run_resource_feedback(_negation(), clock_mhz=12, timeout_seconds=limit)
    assert result["place_and_route"]["success"] is False
    assert result["checks"][-1] == {
        "name": "logic_fits_device",
        "verdict": "undetermined",
        "detail": f"nextpnr exceeded {limit} s",
    }
    assert "core_logic_cells" not in result


@any_flow
@pytest.mark.parametrize(
    ("failing_run", "step"),
    [(1, "synthesis"), (2, "harness"), pytest.param(3, "harness", marks=real_flow)],
)
def test_a_failed_synthesis_or_harness_step_is_undetermined(
    failing_run: int, step: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first Yosys run that fails stops the check at that step, with the tool's own error line."""
    script = (
        'case "$1" in -V) exec @TOOL@ -V ;; esac\n'
        f'echo run >> "{tmp_path}/runs"\n'
        f'if [ "$(/usr/bin/wc -l < "{tmp_path}/runs")" -eq {failing_run} ]; then\n'
        "  echo 'reading'; echo 'ERROR: No space left on device'; exit 1\n"
        "fi\n"
        'exec @TOOL@ "$@"'
    )
    _put_before(tmp_path, monkeypatch, "yosys", script)
    result = feedback.run_resource_feedback(
        _negation(), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert result["checks"][-1] == {
        "name": step,
        "verdict": "undetermined",
        "detail": "ERROR: No space left on device",
    }
    assert result["verdict"] == "undetermined"
    assert (tmp_path / "runs").read_text(encoding="utf-8") == "run\n" * failing_run


@real_flow
def test_a_place_and_route_failure_without_a_capacity_marker_is_undetermined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A routed design whose report cannot be written says nothing about the capacity."""
    script = (
        'case "$1" in --version) exec @TOOL@ --version ;; esac\n'
        '/bin/mkdir report.json\nexec @TOOL@ "$@"'
    )
    _put_before(tmp_path, monkeypatch, "nextpnr-ice40", script)
    result = feedback.run_resource_feedback(
        _negation(), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert result["place_and_route"]["success"] is False
    check = result["checks"][-1]
    assert (check["name"], check["verdict"]) == ("logic_fits_device", "undetermined")
    assert "ERROR: Failed to open report file 'report.json' for writing." in check["detail"]
    assert "core_logic_cells" not in result


@real_flow
def test_studio_ice40_synthesis_leaves_no_scopeinfo_for_nextpnr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Yosys 0.70's $scopeinfo cells are deleted, so nextpnr 0.6 places the design.

    Left in, nextpnr stops with "no BELs remaining to implement cell type
    '$scopeinfo'" on this same 2x2 layer.
    """
    kept = tmp_path / "design.json"
    _put_before(
        tmp_path,
        monkeypatch,
        "yosys",
        f'@TOOL@ "$@" || exit\nif [ -f design.json ]; then /bin/cp design.json "{kept}"; fi',
    )
    source = feedback.with_instanced_primitives(_dense(2, 2).emit_sv())
    result = synthesis.run_synthesis(source, "ice40")
    assert result["success"] is True, result
    netlist = json.loads(kept.read_text(encoding="utf-8"))
    types = {c["type"] for m in netlist["modules"].values() for c in m.get("cells", {}).values()}
    assert "$scopeinfo" not in types
    routed = synthesis.run_pnr(str(kept), "ice40")
    assert routed["success"] is True, routed.get("log_excerpt")


@real_flow
def test_a_layer_with_port_weights_is_judged_by_its_routed_result_alone() -> None:
    """Port weights build a runtime multiplier; there is no bound, only the routed checks."""
    result = feedback.run_resource_feedback(
        _dense_with_ports(True, False), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert "estimate" not in _verdicts(result)
    assert result["estimate_comparison"].startswith(
        "not applicable: operand source, type or parameter outside the calibration"
    )
    assert result["core_logic_cells"] > 901


@any_flow
@pytest.mark.parametrize(
    ("program", "detail"),
    [
        (f"#!/bin/sh\n{_HANGS}\n", "yosys -V exceeded 5.0 s"),
        ("#!/bin/sh\nexit 0\n", "yosys -V printed no version"),
        ("#!/no/such/interpreter\n", "yosys -V cannot run: [Errno 2] No such file or directory"),
    ],
    ids=["hangs", "silent", "cannot-start"],
)
def test_a_tool_version_that_cannot_be_read_is_undetermined(
    program: str, detail: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool that hangs, says nothing or does not start leaves the toolchain undetermined."""
    _put_before(tmp_path, monkeypatch, "yosys", "")
    (tmp_path / "tools" / "yosys").write_text(program, encoding="utf-8")
    result = feedback.run_resource_feedback(
        _negation(),
        clock_mhz=12,
        timeout_seconds=5.0,  # expires: one of the three tools never ends
    )
    (check,) = result["checks"]
    assert (check["name"], check["verdict"]) == ("toolchain", "undetermined")
    assert detail in check["detail"]
    assert result["verdict"] == "undetermined"


@real_flow
def test_a_routed_design_without_a_logic_cell_count_is_undetermined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A router whose report counts its logic cells under another name cannot pass the capacity check."""
    script = (
        'case "$1" in --version) exec @TOOL@ --version ;; esac\n'
        '@TOOL@ "$@" || exit\nexec /usr/bin/sed -i s/ICESTORM_LC/OTHER_LC/ report.json'
    )
    _put_before(tmp_path, monkeypatch, "nextpnr-ice40", script)
    result = feedback.run_resource_feedback(
        _dense(2, 2), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert result["place_and_route"]["success"] is True
    assert "OTHER_LC" in result["place_and_route"]["utilisation"]
    verdicts = _verdicts(result)
    assert verdicts["logic_fits_device"] == "undetermined"
    assert verdicts["estimate"] == "undetermined"
    assert result["core_logic_cells"] is None


def test_unbound_resource_reports_cannot_qualify_for_replay(tmp_path: Path) -> None:
    """Check real emission for a different clock and an adapter lacking a native bundle."""
    graph = _dense(2, 2)
    with pytest.raises(ValueError, match="timeout_seconds must be positive"):
        feedback.run_resource_feedback(
            graph,
            clock_mhz=12,
            timeout_seconds=0,  # expires: zero is refused
        )
    with pytest.raises(ValueError, match="route replay requires a native RTL bundle"):
        feedback.run_resource_feedback(
            _LoweredEstimate(graph, 10),
            clock_mhz=12,
            timeout_seconds=TOOL_TIMEOUT_S,
            replay_directory=tmp_path,
        )

    class OtherClock(_LoweredEstimate):
        """Emit the same graph at a different clock than the request."""

        def emit_sv_with_report(self, target: str, clock_mhz: int) -> tuple[str, Mapping[str, Any]]:
            """Retain the engine's actual report for the alternate frequency."""
            verilog, report = self._graph.emit_sv_with_report(target, clock_mhz + 1)
            return verilog, report

    with pytest.raises(ValueError, match="unbound estimate differs"):
        feedback.run_resource_feedback(
            OtherClock(graph, 10), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
        )


@real_flow
def test_missing_elaborator_blocks_resource_qualification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Yosys and nextpnr alone cannot attest the assembled device design."""
    for name in ("yosys", "nextpnr-ice40"):
        executable = shutil.which(name)
        assert executable is not None
        (tmp_path / name).symlink_to(executable)
    monkeypatch.setenv("PATH", str(tmp_path))
    result = feedback.run_resource_feedback(
        _dense(2, 2), clock_mhz=12, timeout_seconds=TOOL_TIMEOUT_S
    )
    assert result["verdict"] == "undetermined"
    assert _verdicts(result) == {"toolchain": "undetermined"}
    assert "iverilog" in result["checks"][0]["detail"]


@pytest.mark.skipif(
    shutil.which("yosys") is None or shutil.which("nextpnr-ice40") is None,
    reason="needs Yosys and nextpnr-ice40",
)
def test_studio_pnr_names_real_pin_and_logic_shortages(tmp_path: Path) -> None:
    """Real routes name an I/O shortage and a logic overflow, and route a design that fits.

    Each design is synthesised by the real Yosys and routed by the real router on
    the UP5K SG48: 64 inputs and 64 outputs exceed the package's pins, and 5600
    registers with their feedback logic exceed the device's logic cells.
    """
    designs = {
        "fits": "module top(input wire clk, input wire a, output reg y);\n"
        "  always @(posedge clk) y <= ~a;\nendmodule\n",
        "pins": "module top(input wire [63:0] a, output wire [63:0] y);\n"
        "  assign y = ~a;\nendmodule\n",
        "logic": "module top(input wire clk, input wire a, output wire y);\n"
        "  reg [5599:0] r;\n"
        "  always @(posedge clk) r <= {r[5598:0], r[5599] ^ a} ^ {r[2799:0], r[5599:2800]};\n"
        "  assign y = r[5599];\nendmodule\n",
    }
    results = {}
    for name, source in designs.items():
        folder = tmp_path / name
        folder.mkdir()
        (folder / "top.v").write_text(source, encoding="utf-8")
        subprocess.run(
            [
                "yosys",
                "-q",
                "-p",
                "read_verilog top.v; synth_ice40 -top top; write_json design.json",
            ],
            cwd=folder,
            check=True,
            capture_output=True,
        )
        results[name] = synthesis.run_pnr(str(folder / "design.json"), "ice40", output_dir=folder)
    assert results["fits"]["success"] is True
    assert (tmp_path / "fits" / "design.asc").stat().st_size > 0
    assert results["pins"]["success"] is False
    assert results["pins"]["error"] == (
        "the design needs more I/O pins than the package has; "
        "wrap the core in an I/O harness or choose a larger package"
    )
    assert results["logic"]["success"] is False
    assert results["logic"]["error"] == "the design needs more logic than the device has"
