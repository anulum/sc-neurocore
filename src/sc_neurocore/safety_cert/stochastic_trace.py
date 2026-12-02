# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stimulated stochastic graph and switching trace

"""Capture declared stochastic graph windows with the ordinary Icarus testbench."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from sc_neurocore.compiler._ir_equivalence_reference import RESET_CYCLES, Reference
from sc_neurocore.safety_cert._graph_cosim_model import Cycle as Cycle
from sc_neurocore.safety_cert._graph_cosim_model import trace
from sc_neurocore.safety_cert.dense_cosim import CosimError, SimulatorUnavailableError
from sc_neurocore.safety_cert.graph_cosim import GraphCosimulation, _read_trace, _testbench
from sc_neurocore.studio.bit_true_execution import (
    NativeExecutionError,
    native_tool_version,
    run_native_command,
)
from sc_neurocore.studio.resource_feedback import with_instanced_primitives

_BENCH = "scn_stochastic_window_tb"
_CAPTURE = "scn_stochastic_window_capture"


def capture_stochastic_trace(
    name: str,
    graph: Reference,
    verilog: str,
    rows: tuple[Cycle, ...],
    *,
    activity_path: Path | None,
    timeout_seconds: float,
) -> GraphCosimulation:
    """Compare one declared stimulus in Icarus and capture its VCD.

    Parameters
    ----------
    name : str
        Verified module name.
    graph : Reference
        Independent reference for that graph.
    verilog : str
        SystemVerilog under test.
    rows : tuple of Cycle
        Packed stimuli on consecutive edges, including the reset prefix.
    activity_path : Path
        Optional file receiving captured switching values on successful simulation.
    timeout_seconds : float
        Wall-clock limit for each invocation of Icarus.

    Returns
    -------
    GraphCosimulation
        Both traces with exact simulator inputs and tool identities. A caller
        can inspect disagreement as well as a passing trace.

    Raises
    ------
    ValueError
        A stimulus has too few cycles or the module name belongs to the harness.
    SimulatorUnavailableError
        Icarus Verilog is absent.
    CosimError
        The simulator fails, a trace is incomplete, or there is runtime termination.
    """
    minimum = RESET_CYCLES + graph.delay + 1
    if len(rows) < minimum:
        raise ValueError(f"graph co-simulation needs at least {minimum} cycles")
    if name in {_BENCH, _CAPTURE}:
        raise ValueError("the graph name is reserved by the stochastic testbench")
    tools = {tool: shutil.which(tool) for tool in ("iverilog", "vvp")}
    iverilog, vvp = tools["iverilog"], tools["vvp"]
    if iverilog is None or vvp is None:
        raise SimulatorUnavailableError("Icarus Verilog (iverilog and vvp) is required")
    expected, termination = trace(graph, rows)
    if termination is not None:
        raise CosimError("runtime termination prevents a complete stochastic observation")
    bench = _testbench(name, _BENCH, graph, rows)
    if activity_path is not None:
        bench += f"""
module {_CAPTURE};
string waveform;
initial begin
    if (!$value$plusargs("activity=%s", waveform)) $fatal(1, "missing activity path");
    $dumpfile(waveform);
    $dumpvars(0, {_BENCH}.subject);
end
endmodule
"""
    source = with_instanced_primitives(verilog)
    with tempfile.TemporaryDirectory(prefix="scn-stochastic-trace-") as directory:
        work = Path(directory)
        dut, tb, program, wave = (
            work / file for file in ("design.sv", "tb.sv", "design.vvp", "activity.vcd")
        )
        dut.write_text(source, encoding="utf-8")
        tb.write_text(bench, encoding="utf-8")
        try:
            run_native_command(
                [
                    iverilog,
                    "-g2012",
                    "-s",
                    _BENCH,
                    *(("-s", _CAPTURE) if activity_path is not None else ()),
                    "-o",
                    str(program),
                    str(dut),
                    str(tb),
                ],
                timeout_seconds=timeout_seconds,
            )
            result = run_native_command(
                [
                    vvp,
                    "-n",
                    str(program),
                    *([f"+activity={wave}"] if activity_path is not None else []),
                ],
                timeout_seconds=timeout_seconds,
            )
        except NativeExecutionError as error:
            raise CosimError(str(error)) from error
        observed = _read_trace(result.stdout, graph, len(expected))
        if activity_path is not None:
            # A complete trace means simulated time passed zero, so the capture
            # module has already opened its VCD file.
            shutil.copyfile(wave, activity_path)
    versions = {
        "iverilog": native_tool_version(iverilog, "iverilog"),
        "vvp": native_tool_version(vvp, "vvp"),
    }
    return GraphCosimulation(graph, rows, expected, observed, bench, source, versions)


def require_agreement(simulation: GraphCosimulation, subject: str) -> None:
    """Refuse a captured simulation whose RTL trace departs from its reference.

    Parameters
    ----------
    simulation : GraphCosimulation
        Result of one stochastic capture.
    subject : str
        Name of the design under test, used in the diagnostic.

    Raises
    ------
    CosimError
        The RTL and reference traces differ at some cycle.
    """
    if simulation.first_difference is not None:
        raise CosimError(
            f"{subject} disagrees with its reference at cycle {simulation.first_difference}"
        )
