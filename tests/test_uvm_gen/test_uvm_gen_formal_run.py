# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The generated proof job of the UVM bundle, run with SymbiYosys

"""Run the generated proof job and let a simulator read the same properties."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler._sby_runner import SbyRun, run_sby_task
from sc_neurocore.uvm_gen import RTLModule, UVMGenerator
from tests.formal_property_check_support import needs_formal
from tests.package_copy import REPOSITORY
from tools.host_limits import time_limit

LIF = (REPOSITORY / "hdl" / "sc_lif_neuron.v").read_text(encoding="utf-8")
COUNTER = """module counter(input wire clk, input wire rst, input wire go, output reg [3:0] n,
               output reg ready);
    always @(posedge clk)
        if (rst) begin n <= 4'd9; ready <= 1'b1; end
        else begin n <= n + {3'd0, go}; ready <= go; end
endmodule
"""


def _write(folder: Path, source: str) -> tuple[str, Path]:
    """Write a module and beside it the folder of its generated files; return its name and that folder."""
    rtl = RTLModule.from_verilog_source(source)
    bundle = folder / "uvm"
    bundle.mkdir(parents=True)
    (folder / f"{rtl.name}.v").write_text(source, encoding="utf-8")
    for name, text in UVMGenerator().generate(rtl).to_dict().items():
        (bundle / name).write_text(text, encoding="utf-8")
    return rtl.name, bundle


def _prove(name: str, bundle: Path) -> SbyRun:
    """Run the generated job in its folder. At the limit the runner ends Yosys and the solver too."""
    return run_sby_task(bundle, f"{name}_verify.sby", timeout_s=time_limit(120))


@needs_formal
@pytest.mark.parametrize("source", [LIF, COUNTER], ids=["active-low", "active-high"])
def test_the_generated_job_proves_a_correct_module(tmp_path: Path, source: str) -> None:
    """The job reads the module from one folder up and proves every output, whatever its reset value."""
    done = _prove(*_write(tmp_path, source))
    assert done.returncode == 0, done.stdout
    assert done.verdict == "PASS"


@needs_formal
@pytest.mark.parametrize(
    ("change", "output"),
    [(("ready <= 1'b1;", ""), "ready"), (("n <= 4'd9;", "n <= n + 4'd1;"), "n")],
)
def test_the_generated_job_finds_an_output_that_the_reset_misses(
    tmp_path: Path, change: tuple[str, str], output: str
) -> None:
    """A register without a reset value fails, and the job names its assertion."""
    broken = COUNTER.replace(*change)
    assert broken != COUNTER
    if output == "ready":
        broken = broken.replace(
            "else begin n <= n + {3'd0, go}; ready <= go; end", "else n <= n + 1;"
        )
        broken = broken.replace("endmodule", "    always @(posedge clk) ready <= go;\nendmodule")
    done = _prove(*_write(tmp_path, broken))
    assert done.returncode == 2, done.stdout
    assert done.counterexample is not None
    assert f"counter_formal.checks.a_{output}_held" in done.counterexample


@needs_formal
def test_a_job_without_an_assertion_is_an_error(tmp_path: Path) -> None:
    """When the properties are taken out, the job stops and does not pass."""
    name, bundle = _write(tmp_path, COUNTER)
    bind = bundle / f"{name}_bind.sv"
    kept = [
        line for line in bind.read_text(encoding="utf-8").splitlines() if ": assert (" not in line
    ]
    bind.write_text("\n".join(kept) + "\n", encoding="utf-8")
    done = _prove(name, bundle)
    assert done.returncode == 16, done.stdout
    assert "selection contains 0 elements" in done.stdout


@pytest.mark.skipif(shutil.which("verilator") is None, reason="Verilator is not on PATH")
@pytest.mark.parametrize("source", [LIF, COUNTER], ids=["active-low", "active-high"])
def test_a_simulator_reads_the_same_properties(tmp_path: Path, source: str) -> None:
    """Outside Yosys the file binds its concurrent assertions to the module."""
    name, bundle = _write(tmp_path, source)
    subprocess.run(
        ["verilator", "--lint-only", "--assert", "-Wno-fatal", "--top-module", name]
        + [str(tmp_path / f"{name}.v"), str(bundle / f"{name}_bind.sv")],
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(120),
    )
    text = (bundle / f"{name}_bind.sv").read_text(encoding="utf-8")
    assert text.count(": assert property(") == 4


@pytest.mark.parametrize(
    "source",
    [
        "module gates(input wire a, output wire y); assign y = a; endmodule",
        "module sink(input wire clk, input wire rst_n, input wire a); endmodule",
        "module bank(input wire clk, input wire rst_n, output reg [7:0] y [0:3]); endmodule",
    ],
    ids=["no-clock", "no-output", "only-an-array"],
)
def test_a_module_without_a_property_gets_no_job(tmp_path: Path, source: str) -> None:
    """Neither the job nor the property file is written, and the file list names neither."""
    name, bundle = _write(tmp_path, source)
    written = sorted(path.name for path in bundle.iterdir())
    assert not [entry for entry in written if entry.endswith((".sby", "_bind.sv"))]
    rtl = RTLModule.from_verilog_source(source)
    assert set(UVMGenerator().generate(rtl).filelist) <= set(written)
    assert UVMGenerator().generate_formal_links(rtl) == []
    assert "_bind" not in (bundle / f"{name}.f").read_text(encoding="utf-8")


def test_the_simulator_list_names_the_module_and_every_source(tmp_path: Path) -> None:
    """The Makefile starts the simulator with this list, which the bundle did not hold before."""
    name, bundle = _write(tmp_path, COUNTER)
    listed = [
        line
        for line in (bundle / f"{name}.f").read_text(encoding="utf-8").splitlines()
        if not line.startswith("//")
    ]
    assert f"FLIST  = {name}.f" in (bundle / "Makefile").read_text(encoding="utf-8")
    assert all((bundle / entry).is_file() for entry in listed)
    assert sorted(listed) == sorted([f"../{name}.v", *(path.name for path in bundle.glob("*.sv"))])


@pytest.mark.parametrize(("source", "values"), [(LIF, ("0", "1")), (COUNTER, ("1", "0"))])
def test_the_testbench_starts_in_reset_and_leaves_it(source: str, values: tuple[str, str]) -> None:
    """An active-high reset starts at 1; it was driven like an active-low one before."""
    rtl = RTLModule.from_verilog_source(source)
    assert rtl.reset_port is not None
    top = UVMGenerator().generate(rtl).top_sv
    reset = rtl.reset_port.name
    assert f"logic {reset} = {values[0]};" in top
    assert f"{reset} = {values[0]};\n        #20;\n        {reset} = {values[1]};" in top
