# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — First spikes from reset for the bounded catalogue checks

"""Drive the committed RTL from reset until the first spike under a legal input.

An assertion about one transition can hold for every predecessor without
showing that a run from reset can produce a spike. Drive the circuit and
its formal harness together. The circuit exposes the event clock and output
words. The harness checks the same assertions along the whole trace.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from tests.toolchain_support import require_executable
from tools.host_limits import time_limit

CATALOGUE = Path(__file__).resolve().parents[1] / "hdl" / "formal" / "catalogue"
VOLTAGE_AND_REFRACTORY = "cell_u.v_out, cell_u.refractory_out"
DRIVE_FOUR = ".current_t(64'sd17179869184)"


@pytest.mark.parametrize(
    ("module", "drive", "outputs", "first", "expected"),
    [
        (
            "sc_brunel_wang",
            ".s_ampa_ext_t(32'sd32768000), .s_ampa_rec_t(32'sd32768000), "
            ".s_nmda_rec_t(32'sd32768000), .s_gaba_t(32'sd0)",
            VOLTAGE_AND_REFRACTORY,
            2,
            (-3604480, 131072),
        ),
        (
            "sc_compte_wm",
            ".current_t(32'sd131072), .recurrent_event_t(1'b1), "
            ".external_event_t(1'b1), .inhibitory_event_t(1'b0)",
            VOLTAGE_AND_REFRACTORY,
            72,
            (-3932160, 131072),
        ),
        (
            "sc_nmda_autapse",
            ".current_t(32'sd196608)",
            VOLTAGE_AND_REFRACTORY,
            66,
            (-3866624, 131072),
        ),
        ("sc_mat", DRIVE_FOUR, VOLTAGE_AND_REFRACTORY, 500, (81751767163, 8589934592)),
        (
            "sc_non_resetting_lif",
            DRIVE_FOUR,
            VOLTAGE_AND_REFRACTORY,
            500,
            (81751767163, 8589934592),
        ),
        (
            "sc_wb_nmda_magnesium_block",
            ".start(!cell_u.busy), .current_t(64'sd21474836480)",
            "cell_u.ready, cell_u.busy",
            357,
            (1, 0),
        ),
    ],
    ids=("brunel-wang", "compte", "autapse", "mat", "lif", "magnesium-block"),
)
def test_first_spike_after_reset(
    tmp_path: Path,
    module: str,
    drive: str,
    outputs: str,
    first: int,
    expected: tuple[int, int],
) -> None:
    """Check the first event clock and the outputs visible on that clock.

    Parameters
    ----------
    tmp_path : Path
        Directory for this circuit's test bench and compiled simulation.
    module : str
        Name of the catalogue circuit and its Verilog file.
    drive : str
        Named input connections for the fixed drive after reset.
    outputs : str
        Two circuit outputs to sample after the first spike.
    first : int
        Expected clock of the spike, counting from one after reset.
    expected : tuple[int, int]
        Expected output words in the circuit's own representation.
    """
    bench = tmp_path / "first_spike.sv"
    binary = tmp_path / "first_spike.vvp"
    bench.write_text(
        f"""
module first_spike;
    reg clk = 0;
    reg rst_n = 0;
    wire fired;
    integer i;

    {module} cell_u(.clk(clk), .rst_n(rst_n), .event_out(fired), {drive});

    {module}_formal monitor(.clk(clk), .rst_n(rst_n), {drive});

    initial begin
        #2 clk = 1;
        #2 clk = 0;
        if (fired !== 1'b0) $fatal(1, "event during reset");
        rst_n = 1;
        for (i = 1; i <= {first}; i = i + 1) begin
            #2 clk = 1;
            #2 clk = 0;
            if (fired !== (i == {first})) $fatal(1, "unexpected event bit at clock %0d", i);
        end
        $display("%0d %0d", {outputs});
        // One more rising edge checks the result of the event in the monitor.
        #2 clk = 1;
        #2 clk = 0;
        if (fired !== 1'b0) $fatal(1, "event lasted more than one clock");
    end
endmodule
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            require_executable("iverilog"),
            "-g2012",
            "-DFORMAL",
            "-s",
            "first_spike",
            "-o",
            str(binary),
            str(CATALOGUE / f"{module}.v"),
            str(CATALOGUE / f"{module}_formal.v"),
            str(bench),
        ],
        check=True,
        timeout=time_limit(60),
    )
    trace = subprocess.run(
        [require_executable("vvp"), str(binary)],
        capture_output=True,
        check=False,
        text=True,
        timeout=time_limit(60),
    )
    assert trace.returncode == 0, trace.stdout + trace.stderr
    # Icarus can print a failed immediate assertion and still exit successfully.
    assert not trace.stderr, trace.stderr
    assert trace.stdout.strip() == f"{expected[0]} {expected[1]}", trace.stdout
