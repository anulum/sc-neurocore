# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Formal equivalence checker

"""Generate and run formal equivalence proofs between two Verilog neurons.

Uses SymbiYosys (sby) for bounded model checking. The miter circuit drives the
design under test and a reference model with the same symbolic inputs. When the
outputs agree for every sequence of inputs up to depth N, the two are equal up to
that depth; longer sequences and the Python class behind the reference are not
part of the proof.

A pre-built proof lives in hdl/equiv/. This module generates the miter for two
modules with the ports of ``sc_lif_neuron`` and, on request, runs the proof in a
temporary directory, so a run writes nothing into the source tree.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

HDL_DIR = Path(__file__).resolve().parent.parent.parent.parent / "hdl"
EQUIV_DIR = HDL_DIR / "equiv"
ENGINE = "smtbmc z3"
EQUIV_STATUSES = ("PROVED", "REFUTED", "NOT_RUN", "TOOL_MISSING", "TIMEOUT", "ERROR")
# SymbiYosys's own verdict words, as its status line prints them.
_SBY_HOLDS = "PASS"
_SBY_REFUTED = "FAIL"
_SBY_TIMEOUT = "TIMEOUT"
_VERDICT_STATUS = {_SBY_HOLDS: "PROVED", _SBY_REFUTED: "REFUTED", _SBY_TIMEOUT: "TIMEOUT"}
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# SymbiYosys enforces ``timeout_s`` itself and stops its solvers; the process limit
# only catches a run that outlives its own timeout.
_PROCESS_MARGIN_S = 60.0
# The miter of ``generate_miter`` holds its reset for the first clocks. A shorter
# check ends before the outputs are compared once.
_LEAST_DEPTH = 5


@dataclass
class EquivResult:
    """Result of a formal equivalence check.

    ``status`` is one of :data:`EQUIV_STATUSES`: ``"PROVED"`` (no mismatch up to
    ``depth`` cycles), ``"REFUTED"`` (a counterexample), ``"NOT_RUN"``,
    ``"TOOL_MISSING"``, ``"TIMEOUT"`` or ``"ERROR"``. ``passed`` is true exactly
    when the status is ``"PROVED"``.
    """

    module: str
    passed: bool
    depth: int
    engine: str
    log: str
    status: str

    def __post_init__(self) -> None:
        """Refuse an unknown status or a ``passed`` flag that contradicts it."""
        if self.status not in EQUIV_STATUSES:
            raise ValueError(f"unknown equivalence status: {self.status!r}")
        if self.passed != (self.status == "PROVED"):
            raise ValueError("passed must be True exactly when the status is PROVED")

    def summary(self) -> str:
        """Return a one-line verdict for the equivalence proof result."""
        return (
            f"Equivalence [{self.module}]: {self.status} "
            f"(BMC depth={self.depth}, engine={self.engine})"
        )


def generate_miter(
    dut_module: str,
    ref_module: str,
    top_name: str,
    data_width: int = 16,
    fraction: int = 8,
) -> str:
    """Generate a Verilog miter circuit for two modules.

    Both modules must have identical port signatures:
    clk, rst_n, leak_k, gain_k, I_t, noise_in -> spike_out, v_out.
    The clock is the miter's only port. A behavioural clock generator
    (``always #5 clk = ~clk``) cannot be read by a formal flow.
    """
    return f"""\
`timescale 1ns / 1ps
module {top_name} (input wire clk);
    parameter integer DATA_WIDTH = {data_width};
    parameter integer FRACTION = {fraction};

    reg rst_n;
    (* anyseq *) reg signed [DATA_WIDTH-1:0] leak_k;
    (* anyseq *) reg signed [DATA_WIDTH-1:0] gain_k;
    (* anyseq *) reg signed [DATA_WIDTH-1:0] I_t;
    (* anyseq *) reg signed [DATA_WIDTH-1:0] noise_in;

    wire spike_dut, spike_ref;
    wire signed [DATA_WIDTH-1:0] v_dut, v_ref;

    {dut_module} #(
        .DATA_WIDTH(DATA_WIDTH), .FRACTION(FRACTION),
        .V_REST(0), .V_RESET(0), .V_THRESHOLD(1 << FRACTION),
        .REFRACTORY_PERIOD(0)
    ) dut (
        .clk(clk), .rst_n(rst_n), .leak_k(leak_k), .gain_k(gain_k),
        .I_t(I_t), .noise_in(noise_in), .spike_out(spike_dut), .v_out(v_dut)
    );

    {ref_module} #(
        .DATA_WIDTH(DATA_WIDTH), .FRACTION(FRACTION),
        .V_REST(0), .V_RESET(0), .V_THRESHOLD(1 << FRACTION)
    ) ref_inst (
        .clk(clk), .rst_n(rst_n), .leak_k(leak_k), .gain_k(gain_k),
        .I_t(I_t), .noise_in(noise_in), .spike_out(spike_ref), .v_out(v_ref)
    );

    reg [3:0] cyc = 0;
    initial rst_n = 0;
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (cyc == 2) rst_n <= 1;
    end

    always @(posedge clk) begin
        if (rst_n) begin
            assert(spike_dut == spike_ref);
            assert(v_dut == v_ref);
        end
    end
endmodule
"""


def generate_sby(
    top_name: str,
    verilog_files: list[str],
    depth: int = 30,
    engine: str = "smtbmc z3",
    timeout_s: int | None = None,
) -> str:
    """Generate a SymbiYosys .sby proof script.

    The files are read by name from the task directory. With ``timeout_s``,
    SymbiYosys stops the task, and its solvers, after that many seconds and
    reports ``TIMEOUT``.
    """
    files_block = "\n".join(verilog_files)
    reads = "\n".join(f"read -formal {Path(f).name}" for f in verilog_files)
    limit = "" if timeout_s is None else f"timeout {timeout_s}\n"
    return f"""\
[tasks]
bmc

[options]
bmc: mode bmc
bmc: depth {depth}
{limit}
[engines]
{engine}

[script]
{reads}
prep -top {top_name}

[files]
{files_block}
"""


def _result(module: str, depth: int, status: str, log: str) -> EquivResult:
    """Build a result whose ``passed`` flag follows its status."""
    return EquivResult(
        module=module,
        passed=status == "PROVED",
        depth=depth,
        engine=ENGINE,
        log=log,
        status=status,
    )


def _check_limits(depth: int, timeout_s: int) -> None:
    """Refuse a check that ends before the outputs are compared, or at once."""
    if depth < _LEAST_DEPTH:
        raise ValueError(
            f"depth must be at least {_LEAST_DEPTH}: a check of depth {depth} ends before "
            "the reset does and compares nothing"
        )
    if timeout_s < 1:
        raise ValueError("timeout_s must be at least 1")


def check_equivalence(
    dut_verilog: str = "sc_lif_neuron",
    ref_verilog: str = "sc_lif_reference",
    depth: int = 30,
    run: bool = False,
    *,
    data_width: int = 16,
    fraction: int = 8,
    timeout_s: int = 300,
    dut_dir: Path | None = None,
    ref_dir: Path | None = None,
) -> EquivResult:
    """Check formal equivalence between DUT and reference.

    With ``run=True`` the DUT source (``dut_dir``/``<dut_verilog>.v``, default
    ``hdl/``) and the reference source (``ref_dir``/``<ref_verilog>.v``, default
    ``hdl/equiv/``) are copied into a temporary directory with a generated miter
    and ``.sby`` script, and SymbiYosys runs there: nothing is written into
    ``hdl/`` or ``hdl/equiv/``. ``data_width``, ``fraction``, ``timeout_s``,
    ``dut_dir`` and ``ref_dir`` are keyword-only.

    Parameters
    ----------
    dut_verilog : str, default="sc_lif_neuron"
        DUT module name; a Verilog identifier.
    ref_verilog : str, default="sc_lif_reference"
        Reference module name; a Verilog identifier different from the DUT's.
    depth : int, default=30
        BMC depth (number of clock cycles to check); at least 5, because the reset
        takes the first ones and the outputs are compared after it.
    run : bool, default=False
        If True, run SymbiYosys (``sby``, ``yosys`` and ``z3`` on ``PATH``).
        If False, nothing runs and the status is ``"NOT_RUN"``.
    data_width : int, default=16
        Fixed-point width passed to both modules.
    fraction : int, default=8
        Number of fraction bits passed to both modules.
    timeout_s : int, default=300
        Time limit SymbiYosys enforces on the proof; at least 1.
    dut_dir : Path | None, default=None
        Directory of the DUT source, or None for ``hdl/``.
    ref_dir : Path | None, default=None
        Directory of the reference source, or None for ``hdl/equiv/``.

    Returns
    -------
    EquivResult
        ``"PROVED"``, ``"REFUTED"``, ``"TIMEOUT"`` or ``"ERROR"`` from the run,
        ``"TOOL_MISSING"`` when the toolchain is not on ``PATH``, or
        ``"NOT_RUN"``; ``passed`` is true only for ``"PROVED"``.

    Raises
    ------
    ValueError
        If a module name is not a Verilog identifier, the two names are equal,
        ``depth`` is below 5, ``timeout_s`` is below 1, or (when run) a source file
        does not exist.
    RuntimeError
        If SymbiYosys outlives its own time limit by more than a minute.
    """
    for name in (dut_verilog, ref_verilog):
        if not _IDENTIFIER.fullmatch(name):
            raise ValueError(f"module name must be a Verilog identifier: {name!r}")
    if dut_verilog == ref_verilog:
        raise ValueError("the DUT and reference module names must differ")
    _check_limits(depth, timeout_s)
    if not run:
        return _result(
            dut_verilog,
            depth,
            "NOT_RUN",
            "Not run: pass run=True with SymbiYosys, Yosys and Z3 on PATH.",
        )
    dut_source = (HDL_DIR if dut_dir is None else dut_dir) / f"{dut_verilog}.v"
    ref_source = (EQUIV_DIR if ref_dir is None else ref_dir) / f"{ref_verilog}.v"
    for source in (dut_source, ref_source):
        if not source.is_file():
            raise ValueError(f"Verilog source not found: {source}")

    from sc_neurocore.compiler._sby_runner import (
        formal_tools_available,
        raise_for_incomplete,
        run_sby_task,
    )

    if not formal_tools_available("z3"):
        return _result(
            dut_verilog, depth, "TOOL_MISSING", "SymbiYosys, Yosys or Z3 is not on PATH."
        )
    top = f"equiv_{dut_verilog}"
    with tempfile.TemporaryDirectory(prefix="sc_neurocore_equiv_") as work:
        workdir = Path(work)
        shutil.copyfile(dut_source, workdir / dut_source.name)
        shutil.copyfile(ref_source, workdir / ref_source.name)
        (workdir / f"{top}.v").write_text(
            generate_miter(dut_verilog, ref_verilog, top, data_width, fraction), encoding="utf-8"
        )
        script = generate_sby(
            top, [dut_source.name, ref_source.name, f"{top}.v"], depth=depth, timeout_s=timeout_s
        )
        (workdir / f"{top}.sby").write_text(script, encoding="utf-8")
        outcome = run_sby_task(workdir, f"{top}.sby", timeout_s=timeout_s + _PROCESS_MARGIN_S)
    if outcome.verdict in (_SBY_HOLDS, _SBY_REFUTED):
        try:
            raise_for_incomplete(outcome, what="equivalence proof")
        except RuntimeError as error:
            return _result(dut_verilog, depth, "ERROR", str(error))
    status = _VERDICT_STATUS.get(outcome.verdict, "ERROR")
    return _result(dut_verilog, depth, status, outcome.stdout[-2000:])
