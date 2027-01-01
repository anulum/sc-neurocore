# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Cycle-by-cycle evidence for generated compiler graphs

"""Compare the emitted SystemVerilog graph's outputs with its Python reference."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sc_neurocore.compiler._ir_equivalence_reference import (
    MODEL_OPERATIONS,
    RESET_CYCLES,
    Layout,
    Reference,
    Value,
    build_reference,
)
from sc_neurocore.compiler.equivalence_miter import parse_module_interface
from sc_neurocore.compiler.guarantee_summary import summarize_ir_text
from sc_neurocore.compiler.ir_equivalence import prepare_graph_reference
from sc_neurocore.compiler.proof_transforms import RtlArtifact
from sc_neurocore.safety_cert._graph_cosim_model import (
    STIMULUS_SEED,
    Cycle,
    stimulus,
    trace,
)
from sc_neurocore.safety_cert._graph_runtime_checks import PHASE_TAG, match_termination
from sc_neurocore.safety_cert.dense_cosim import CosimError, SimulatorUnavailableError
from sc_neurocore.safety_cert._packet_json import _write_json
from sc_neurocore.hdl.native_tools import (
    NativeExecutionError,
    native_tool_version,
    run_native_command,
)
from sc_neurocore.hdl.binding import RtlReplay, verification_source

_TESTBENCH = "scn_graph_packet_tb"
_TRACE_TAG = "SCN_GRAPH_TRACE"
_TIMEOUT_SECONDS = 30.0


def _layout_record(layout: Layout) -> dict[str, int | bool]:
    """Record packed geometry and the observation window of temporal values."""
    return {name: value for name, value in asdict(layout).items() if value is not None}


@dataclass(frozen=True)
class GraphCosimulation:
    """Declared port order, exact sources, and independent per-edge trace results.

    The packet co-simulator records the actual Icarus testbench top for replay.
    A trace producer without a replay recipe may omit that top.
    """

    graph: Reference
    stimulus: tuple[Cycle, ...]
    reference: tuple[tuple[int, ...], ...]
    rtl: tuple[tuple[int, ...], ...]
    testbench: str
    simulation_source: str
    simulator: dict[str, str]
    runtime_checks: dict[str, object] | None = None
    testbench_top: str | None = None

    @property
    def first_difference(self) -> int | None:
        """Return the first zero-based cycle with unequal output words, if any."""
        return next(
            (
                index
                for index, (expected, actual) in enumerate(
                    zip(self.reference, self.rtl, strict=True)
                )
                if expected != actual
            ),
            None,
        )

    def parameters(self) -> dict[str, Any]:
        """Return the input and output layouts, seed and operation parameters for the packet."""
        labels = {value.signal: value.signal for value in self.graph.inputs}
        labels.update(
            (node.result.signal, f"%{node.result.signal.rsplit('_', 1)[1]}")
            for node in self.graph.operations
        )
        return {
            "inputs": [
                {"name": value.signal, **_layout_record(value.layout)}
                for value in self.graph.inputs
            ],
            "outputs": [
                {"name": port.name, "width": port.width}
                for port in self.graph.ports
                if port.direction == "output"
            ],
            "operations": [
                {
                    "kind": node.kind,
                    "result": labels[node.result.signal],
                    "operands": [labels[value.signal] for value in node.operands],
                    "format": _layout_record(node.result.layout),
                    "constant_words": list(node.result.words),
                    "seed": node.seed,
                    "parameters": {
                        **dict(node.parameters),
                        **({"mode": node.reduce_mode} if node.reduce_mode is not None else {}),
                        **(node.word.parameters() if node.word is not None else {}),
                        **({"result_type": node.state_type} if node.state_type is not None else {}),
                    },
                    "delay_offsets": list(node.offsets),
                }
                for node in self.graph.operations
            ],
            "stimulus_seed": STIMULUS_SEED,
            "reset_cycles": RESET_CYCLES,
            **(
                {
                    "runtime_checks": [
                        {
                            "id": check.id,
                            "kind": check.kind,
                            "condition": labels[check.condition.signal],
                            "enable": None if check.enable is None else labels[check.enable.signal],
                        }
                        for check in self.graph.checks
                    ]
                }
                if self.graph.checks
                else {}
            ),
        }

    def verdict(self) -> dict[str, Any]:
        """Return the comparison, first differing words and digest of the simulated source."""
        difference = self.first_difference
        return {
            "schema": "sc-neurocore.graph-cosimulation.v1",
            "verdict": "AGREE" if difference is None else "DIFFER",
            "cycles": len(self.stimulus),
            "reference_rows": len(self.reference),
            "rtl_rows": len(self.rtl),
            "first_difference": difference,
            "rows_at_first_difference": (
                None
                if difference is None
                else {"reference": self.reference[difference], "rtl": self.rtl[difference]}
            ),
            "compared": (
                "completed output rows and runtime check termination"
                if self.runtime_checks is not None
                else "every declared output port after each rising edge"
            ),
            "simulator": self.simulator,
            **({"runtime_checks": self.runtime_checks} if self.runtime_checks is not None else {}),
            "simulation_source_sha256": hashlib.sha256(
                self.simulation_source.encode("utf-8")
            ).hexdigest(),
        }

    def write_members(self, directory: Path) -> dict[str, Any]:
        """Write traces and standalone sources with the recorded replay recipe.

        Parameters
        ----------
        directory : Path
            Dedicated packet subdirectory that receives the co-simulation members.

        Returns
        -------
        dict[str, Any]
            Verdict written to the packet's co-simulation directory.
        """
        _write_json(directory / "stimulus.json", [asdict(row) for row in self.stimulus])
        _write_json(directory / "reference_trace.json", self.reference)
        _write_json(directory / "rtl_trace.json", self.rtl)
        (directory / "testbench.sv").write_bytes(self.testbench.encode("utf-8"))
        (directory / "simulation.sv").write_bytes(self.simulation_source.encode("utf-8"))
        verdict = self.verdict()
        if self.testbench_top is not None:
            verdict["replay"] = {
                "top": self.testbench_top,
                "sources": [
                    "cosim/simulation.sv",
                    "cosim/testbench.sv",
                ],
            }
        _write_json(directory / "verdict.json", verdict)
        return verdict


def _drive(values: Sequence[Value], row: Cycle, index: int, display: str, *, checked: bool) -> str:
    """Drive a row while the clock is low and mark the two runtime check phases."""
    assignments = [
        f"    input_{port} = {value.layout.bits}'h{word:x};"
        for port, (value, word) in enumerate(zip(values, row.inputs, strict=True))
    ]
    lines = [f"    rst_n = 1'b{row.rst_n};", *assignments]
    if checked:
        lines.insert(0, f'    $display("{PHASE_TAG} {index} before_edge");')
        lines.append(f'    #5 $display("{PHASE_TAG} {index} after_edge");')
        lines.append("    clk = 1;")
    else:
        lines.append("    #5 clk = 1;")
    lines.extend((f"    #1 $display({display.format(index=index)});", "    #4 clk = 0;"))
    return "\n".join(lines)


def _testbench(name: str, bench: str, graph: Reference, rows: Sequence[Cycle]) -> str:
    """Build a standalone Icarus testbench without using user port names as local signals."""
    declarations = ["reg clk;", "reg rst_n;"]
    connections = [".clk(clk)", ".rst_n(rst_n)"]
    outputs = [port for port in graph.ports if port.direction == "output"]
    for index, value in enumerate(graph.inputs):
        declarations.append(f"reg [{value.layout.bits - 1}:0] input_{index};")
        connections.append(f".{value.signal}(input_{index})")
    for index, port in enumerate(outputs):
        declarations.append(f"wire [{port.width - 1}:0] output_{index};")
        connections.append(f".{port.name}(output_{index})")
    output_names = ", ".join(f"output_{index}" for index in range(len(outputs)))
    display = f'"{_TRACE_TAG} {{index}}{" %h" * len(outputs)}"'
    if outputs:
        display += f", {output_names}"
    lines = [
        "`timescale 1ns/1ps",
        f"module {bench};",
        *declarations,
        f"{name} subject({', '.join(connections)});",
        "initial begin",
        "    clk = 0;",
        "    rst_n = 1;",
        *(
            _drive(graph.inputs, row, index, display, checked=bool(graph.checks))
            for index, row in enumerate(rows)
        ),
        "    $finish;",
        "end",
        "endmodule",
    ]
    return "\n".join(lines) + "\n"


def _read_trace(text: str, graph: Reference, cycles: int) -> tuple[tuple[int, ...], ...]:
    """Parse exact Icarus rows and refuse unknown words, missing cycles or invalid widths."""
    widths = [port.width for port in graph.ports if port.direction == "output"]
    rows: list[tuple[int, ...]] = []
    for line in text.splitlines():
        if not line.startswith(_TRACE_TAG + " "):
            continue
        try:
            _, index, *raw = line.split()
            words = tuple(int(word, 16) for word in raw)
            if (
                int(index) != len(rows)
                or len(words) != len(widths)
                or any(
                    word < 0 or word >= 1 << width
                    for word, width in zip(words, widths, strict=True)
                )
            ):
                raise ValueError("unexpected cycle, output count or word width")
        except ValueError as error:
            raise CosimError(f"invalid graph simulation trace: {line}") from error
        rows.append(words)
    if len(rows) != cycles:
        raise CosimError(f"graph simulation returned {len(rows)} cycles, expected {cycles}")
    return tuple(rows)


def prepare_graph_simulation(artifact: RtlArtifact) -> tuple[Reference, str | None]:
    """Prepare the independent reference for Icarus and report the proof limit.

    Parameters
    ----------
    artifact : RtlArtifact
        Exact IR and SystemVerilog produced from a verified compiler graph.

    Returns
    -------
    tuple[Reference, str | None]
        The reference and any reason bounded equivalence cannot run. A legal
        encoder seed outside the formal envelope is admissible for simulation.

    Raises
    ------
    ValueError
        If an operation, seed or emitted interface is outside the reference domain.
    """
    name, ir, verilog = artifact.name, artifact.ir_text, artifact.verilog
    summary = summarize_ir_text(name, ir, artifact)
    outside = {
        entry["operation"]
        for entry in summary["operations"]
        if entry["operation"] in MODEL_OPERATIONS
        and not any(evidence["class"] == "FORMAL" for evidence in entry["guarantees"])
    }
    if outside != {"sc.encode"}:
        return prepare_graph_reference(name, ir, verilog), None
    reference = build_reference(name, ir)
    if parse_module_interface(verilog, name) != list(reference.ports):
        raise ValueError("the emitted port list differs from the independent graph interface")
    return reference, "sc.encode is outside the library's exact formal parameters"


def cosimulate_graph(
    name: str, graph: Reference, verilog: str, *, cycles: int, replay: RtlReplay | None = None
) -> GraphCosimulation:
    """Run the admitted graph under a deterministic Python and Icarus co-simulation.

    Parameters
    ----------
    name : str
        Verified graph's module name.
    graph : Reference
        Independent model admitted by the compiler's graph reference.
    verilog : str
        Emitted top-level SystemVerilog source.
    replay : RtlReplay | None, default=None
        Independent binding for device-specific RTL.
    cycles : int
        Total rising edges including reset. Must reach an observable post-reset edge.

    Returns
    -------
    GraphCosimulation
        Two complete traces, the exact sources used and the comparison verdict.

    Raises
    ------
    ValueError
        The cycle count is too short to observe the graph.
    SimulatorUnavailableError
        Icarus Verilog is unavailable.
    CosimError
        Icarus failed or output a malformed or incomplete trace.
    """
    if cycles < RESET_CYCLES + graph.delay + 1:
        raise ValueError(
            f"graph co-simulation needs at least {RESET_CYCLES + graph.delay + 1} cycles"
        )
    iverilog, vvp = shutil.which("iverilog"), shutil.which("vvp")
    if iverilog is None or vvp is None:
        raise SimulatorUnavailableError("Icarus Verilog (iverilog and vvp) is required")
    rows = stimulus(graph, cycles)
    expected, expected_end = trace(graph, rows)
    bench = _TESTBENCH + "_" if name == _TESTBENCH else _TESTBENCH
    testbench = _testbench(name, bench, graph, rows)
    if replay is not None and prepare_graph_reference(name, replay.ir, verilog) != graph:
        raise ValueError("simulation reference differs from bound graph")
    source = verification_source(verilog, replay)
    with tempfile.TemporaryDirectory(prefix="scn-graph-cosim-") as scratch:
        work = Path(scratch)
        dut, tb, program = (work / file for file in ("design.sv", "tb.sv", "sim.vvp"))
        dut.write_text(source, encoding="utf-8")
        tb.write_text(testbench, encoding="utf-8")
        try:
            run_native_command(
                [iverilog, "-g2012", "-s", bench, "-o", str(program), str(dut), str(tb)],
                timeout_seconds=_TIMEOUT_SECONDS,
            )
            run = [vvp, "-n", str(program)]
            completed = run_native_command(
                run,
                timeout_seconds=_TIMEOUT_SECONDS,
                accepted_codes=(0, 1) if graph.checks else (0,),
            )
        except NativeExecutionError as error:
            raise CosimError(str(error)) from error
    runtime_checks: dict[str, object] | None = None
    if graph.checks:
        actual_end = match_termination(completed.stdout, completed.returncode, expected_end)
        runtime_checks = {
            "declared": len(graph.checks),
            "observes_outputs": bool(graph.outputs),
            "exit_status": completed.returncode,
            "expected_failure": expected_end.record() if expected_end is not None else None,
            "observed_failure": actual_end,
        }
    actual = _read_trace(completed.stdout, graph, len(expected))
    versions = {
        tool: native_tool_version(path, tool)
        for tool, path in (("iverilog", iverilog), ("vvp", vvp))
    }
    return GraphCosimulation(
        graph,
        rows,
        expected,
        actual,
        testbench,
        source,
        versions,
        runtime_checks,
        testbench_top=bench,
    )
