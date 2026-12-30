# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Exhaustive equation arithmetic across the generated targets

"""Exercise the direct and replayed RTL and both integer kernels on every Q8.8 drive."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler.arithmetic_analysis import analyse_arithmetic, analyse_ir_arithmetic
from sc_neurocore.compiler.equation_ir_compiler import compile_to_ir, recompile_ir
from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract
from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.compiler.verilog_compiler import compile_to_verilog
from sc_neurocore.neurons.equation_builder import EquationNeuron
from tools.host_limits import time_limit

_MAP = {"product": "10 * I", "square": "I ** 2", "cancel": "(I + 100) - 100", "commit": "I + 100"}
_TESTBENCH = """
module tb;
  reg clk = 0, rst_n = 1;
  reg signed [15:0] I_t = 0;
  wire signed [15:0] product_out, square_out, cancel_out, commit_out;
  wire spike_out;
  integer drive;
  arith dut(.*);
  initial begin
    repeat (2) begin
      #1 rst_n = 0;
      #1 clk = 1;
      #1 clk = 0;
      #1 rst_n = 1;
      for (drive = -32768; drive <= 32767; drive = drive + 1) begin
        I_t = drive;
        #1 clk = 1;
        #1 $display("%0d %0d %0d %0d %0d",
                    product_out, square_out, cancel_out, commit_out, spike_out);
        #1 clk = 0;
      end
    end
    $finish(0);
  end
endmodule
"""
_C_MAIN = r"""
#include <stdio.h>
int main(void) {
    arith_state_t s;
    for (int pass = 0; pass < 2; ++pass) {
        arith_reset(&s);
        for (int i = -32768; i <= 32767; ++i) {
            arith_step(&s, (int16_t)i);
            printf("%d %d %d %d %d\n", s.product_out, s.square_out,
                   s.cancel_out, s.commit_out, s.spike_out);
        }
    }
    return 0;
}
"""
_RUST_MAIN = """
fn main() {
    let mut s = ArithState {
        product: 0, product_out: 0, square: 0, square_out: 0,
        cancel: 0, cancel_out: 0, commit: 0, commit_out: 0, spike_out: 0,
    };
    for _ in 0..2 {
        s.reset();
        for drive in i16::MIN..=i16::MAX {
            s.step(drive);
            println!("{} {} {} {} {}", s.product_out, s.square_out, s.cancel_out,
                     s.commit_out, s.spike_out);
        }
    }
}
"""


def _run(folder: Path, *args: str) -> str:
    """Capture the complete output of a real compiler or its generated executable."""
    result = subprocess.run(
        args, cwd=folder, capture_output=True, text=True, timeout=time_limit(120), check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _check_rows(rows: str) -> None:
    """Use independent unbounded arithmetic to count and locate every lost result."""
    first = [32768] * 4
    last = [-32769] * 4
    losses = [0] * 4
    lines = rows.splitlines()
    assert len(lines) == 131072
    for index, row in enumerate(lines):
        drive = index % 65536 - 32768
        product, square, cancel, commit, spike = map(int, row.split())
        actual = product, square, cancel, commit
        raw = 10 * drive, (drive**2) // 256, drive, drive + 25600
        assert spike == 0
        for slot, (got, exact) in enumerate(zip(actual, raw, strict=True)):
            wrapped = (exact + 32768) % 65536 - 32768
            assert got == (wrapped if slot < 2 else min(32767, exact)), (index, slot)
            if got == exact:
                first[slot] = min(first[slot], drive)
                last[slot] = max(last[slot], drive)
            else:
                losses[slot] += 1
    assert first == [-3276, -2896, -32768, -32768]
    assert last == [3276, 2896, 32767, 7167]
    assert losses == [2 * 58983, 2 * 59743, 0, 2 * 25600]


@pytest.mark.parametrize("mode", ["lut-v1", "v2"])
def test_all_drives_across_the_four_generated_targets(mode: str, tmp_path: Path) -> None:
    """Match both resets and every drive against independent overflow boundaries."""
    neuron = EquationNeuron(_MAP.copy(), method="map")
    rtl = compile_to_verilog(neuron, "arith", function_lowering=mode)
    graph = compile_to_ir(neuron, "arith", function_lowering=mode).graph.to_text()
    report = analyse_arithmetic(neuron, QFormat(8, 8), function_lowering=mode)
    assert [(loss.location, loss.required_bits) for loss in report.losses] == [
        ("equation product", 20),
        ("equation square", 24),
        ("equation commit", 17),
    ]
    assert report == analyse_ir_arithmetic(graph)
    assert compile_to_verilog(neuron, "arith", function_lowering=mode) == rtl
    replayed = recompile_ir(graph).graph
    assert replayed.to_text() == graph
    (tmp_path / "tb.sv").write_text(_TESTBENCH, encoding="utf-8")
    for source in (rtl, replayed.emit_sv()):
        (tmp_path / "top.sv").write_text(source, encoding="utf-8")
        _run(tmp_path, "iverilog", "-g2012", "-s", "tb", "-o", "run", "top.sv", "tb.sv")
        _check_rows(_run(tmp_path, "vvp", "-N", "run"))
    for language, name, main, command in (
        ("c", "model.c", _C_MAIN, ("cc", "-std=c11", "-O2")),
        ("rust", "model.rs", _RUST_MAIN, ("rustc", "--edition=2021", "-O")),
    ):
        kernel = generate_bittrue_kernel_from_neuron(
            neuron, "arith", language=language, function_lowering=mode
        )
        (tmp_path / name).write_text(kernel + main, encoding="utf-8")
        _run(tmp_path, *command, name, "-o", "program")
        _check_rows(_run(tmp_path, "./program"))


def test_wide_reset_loss_matches_rtl_even_without_an_integer_mirror(tmp_path: Path) -> None:
    """Observe the negative rail where the LUT-mode integer mirror stops at 32 bits."""
    model = EquationNeuron({"v": "1073741824 * 2"}, method="map")
    assert hardware_numeric_contract(model, QFormat(32, 32)).arithmetic is not None
    contract = hardware_numeric_contract(model, QFormat(32, 32), function_lowering="lut-v1")
    assert contract.arithmetic is None and "128-bit intermediate" in contract.mirror_refusal
    report = contract.arithmetic_analysis
    assert report is not None and report.verdict == "witnessed_loss"
    (loss,) = report.witnessed_losses
    assert loss.before == (1 << 63, 1 << 63) and loss.required_bits == 65
    assert loss.after == report.next_state["v"] == (-(1 << 63), -(1 << 63))
    rtl = compile_to_verilog(model, "wide", data_width=64, fraction=32)
    testbench = """
module tb;
  reg clk = 0, rst_n = 1;
  reg signed [63:0] I_t = 0;
  wire signed [63:0] v_out;
  wire spike_out;
  wide dut(.*);
  initial begin
    #1 rst_n = 0;
    #1 clk = 1;
    #1 clk = 0;
    #1 rst_n = 1;
    #1 clk = 1;
    #1 $display("%0d %0d", v_out, spike_out);
    $finish(0);
  end
endmodule
"""
    (tmp_path / "wide.sv").write_text(rtl + testbench, encoding="utf-8")
    _run(tmp_path, "iverilog", "-g2012", "-s", "tb", "-o", "run", "wide.sv")
    assert _run(tmp_path, "vvp", "-N", "run").split() == [str(-(1 << 63)), "0"]
    assert hardware_numeric_contract(model, QFormat(33, 32)).arithmetic_analysis is None


def test_replay_does_not_treat_a_registered_product_as_combinational() -> None:
    """Earlier input codes in the product register are absent from a reset box."""
    model = EquationNeuron({"v": "10 * I"}, method="map")
    graph = compile_to_ir(model, pipeline_stages=1)
    assert graph.pipeline_registers > 0
    report = analyse_ir_arithmetic(graph.graph.to_text(), from_reset=True)
    assert report.verdict == "unknown" and not report.witness
    assert report.next_state["v"] == (-32768, 32767)
    with pytest.raises(ValueError, match="history"):
        report.require_fit()


def test_analysis_rejects_a_graph_with_changed_source() -> None:
    """A stale source payload cannot stand in for the graph that was compiled."""
    graph = compile_to_ir(EquationNeuron({"v": "10 * I"}, method="map")).graph.to_text()
    altered = graph.replace(b"10 * I".hex(), b"11 * I".hex())
    assert altered != graph
    with pytest.raises(ValueError):
        analyse_ir_arithmetic(altered)
