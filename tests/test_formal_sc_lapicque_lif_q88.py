# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Formal transition checks for the Q8.8 reset LIF

"""Prove the sampled fixed-point recurrence and witness its boundary cases."""

from pathlib import Path
import shutil
import subprocess

import pytest

from sc_neurocore.neurons.universal_dsl import UniversalNeuron

# Compare committed public ports against an independent one-step calculation.
# Both differences and products fit in signed 32 bits for all signed input words.
_HARNESS = """
module check_lif(input clk, input rst_n, input signed [15:0] drive);
    wire signed [15:0] v;
    wire spike;
    sc_lapicque dut(.clk(clk), .rst_n(rst_n), .I_t(drive),
                    .v_out(v), .spike_out(spike));

    // dt=1, tau=20. Bin 127 gives round(256 * exprel(-1/8)) = 241.
    wire signed [31:0] difference = drive - v;
    wire signed [31:0] quotient = difference / 32'sd20;
    wire signed [31:0] update = (quotient * 32'sd241) >>> 8;
    wire signed [31:0] candidate = v + update;
    wire fire = candidate >= 32'sd256;

    reg valid = 0;
    reg expected_spike;
    reg signed [15:0] expected_v;
    always @(posedge clk) begin
        if (!valid) assume(!rst_n);
        valid <= 1;
        expected_spike <= rst_n && fire;
        expected_v <= (!rst_n || fire) ? 16'sd0 : candidate[15:0];
        if (!rst_n) begin
            assert(!spike && v == 0);
        end else if (valid) begin
            assert(spike == expected_spike);
            assert(v == expected_v);
            assert(candidate >= -32'sd32768);
            cover(spike && v == 0 && $past(rst_n && candidate == 256));
            cover(!spike && v == 255);
            cover(spike && $past(rst_n && spike));
            cover(v < 0 && difference > 32767);
            cover(!spike && v == 0 && $past(!rst_n && valid) &&
                  $past(valid && rst_n && v != 0, 2));
        end
    end
endmodule
"""

_JOB = """[options]
mode {mode}
depth {depth}

[engines]
smtbmc z3

[script]
read -formal dut.v check.v
prep -top check_lif -flatten
# Lower the initialised exponential ROM to logic for the induction step.
memory_map
opt -full

[files]
dut.v
check.v
"""


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("yosys", "sby", "z3")),
    reason="Requires Yosys, SBY and Z3",
)
@pytest.mark.parametrize("mode", ["prove", "cover"])
def test_reset_lif_transition(tmp_path: Path, mode: str) -> None:
    """Require an inductive proof and reachable spike, reset and signed-drive cases."""
    source = UniversalNeuron.from_schema("sc_lapicque_lif").to_verilog(
        module_name="sc_lapicque", data_width=16, fraction=8, function_lowering="lut-v1"
    )
    (tmp_path / "dut.v").write_text(source, encoding="utf-8")
    (tmp_path / "check.v").write_text(_HARNESS, encoding="utf-8")
    (tmp_path / "job.sby").write_text(
        _JOB.format(mode=mode, depth=6 if mode == "cover" else 5), encoding="utf-8"
    )
    run = subprocess.run(
        ["sby", "-f", "job.sby"],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stdout[-2500:]
    assert (tmp_path / "job/status").read_text().split()[0] == "PASS"
    assert "DONE (PASS" in run.stdout
    if mode == "cover":
        assert run.stdout.count("Reached cover statement") == 5
    else:
        assert "Temporal induction successful" in run.stdout
