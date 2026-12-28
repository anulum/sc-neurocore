# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li


"""Verify the triangular McKean circuit against its source over a Q32.32 trajectory."""

from pathlib import Path
import re
import subprocess

import numpy as np

from sc_neurocore.neurons.models.sc_triangular_mckean import SCTriangularMcKeanNeuron
from tests.toolchain_support import require_executable
from tools.host_limits import time_limit

ROOT = Path(__file__).parents[1]
RTL = ROOT / "hdl/formal/catalogue/sc_triangular_mckean.v"
SCALE = 1 << 32


def _literal(value: int) -> str:
    """Render a signed current as a 64-bit decimal word."""
    return f"-64'sd{-value}" if value < 0 else f"64'sd{value}"


def _rtl_trace(tmp: Path, currents: list[float]) -> np.ndarray:
    """Read both state variables and the event output of the triangular model."""
    drives = "\n".join(
        f'current_t={_literal(round(x * SCALE))};@(posedge clk);#1;$display("SCM %0d %0d %0d",v,w,event_out);'
        for x in currents
    )
    tb = tmp / "tb.v"
    binary = tmp / "tb"
    tmp.mkdir(parents=True, exist_ok=True)
    tb.write_text(
        f"`timescale 1ns/1ps\nmodule tb;reg clk=0;reg rst_n=0;reg signed[63:0]current_t=0;wire signed[63:0]v,w;wire event_out;always #5 clk=~clk;sc_triangular_mckean uut(.clk(clk),.rst_n(rst_n),.current_t(current_t),.v_out(v),.w_out(w),.event_out(event_out));initial begin #23;rst_n=1;{drives}$finish;end endmodule\n"
    )
    subprocess.run(
        [require_executable("iverilog"), "-g2012", "-o", str(binary), str(RTL), str(tb)],
        check=True,
        timeout=time_limit(120),
    )
    output = subprocess.run(
        [require_executable("vvp"), str(binary)],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    ).stdout
    return np.asarray(
        [
            [int(v) / SCALE, int(w) / SCALE, int(event)]
            for v, w, event in re.findall(r"^SCM (-?\d+) (-?\d+) ([01])$", output, re.M)
        ]
    )


def test_sc_triangular_q3232_tracks_python(tmp_path: Path) -> None:
    """Compare the simulated triangular model with the Python state sequence."""
    currents = [0.3, 0.5, 0.8, 0.1] * 32
    neuron = SCTriangularMcKeanNeuron()
    expected = []
    for current in currents:
        event = neuron.step(current)
        expected.append((neuron.v, neuron.w, event))
    actual = _rtl_trace(tmp_path, currents)
    np.testing.assert_array_equal(actual[:, 2], np.asarray(expected)[:, 2])
    np.testing.assert_allclose(actual[:, :2], np.asarray(expected)[:, :2], atol=2e-6, rtol=0)


def test_yosys_synthesises_committed_rtl() -> None:
    """Synthesize and check the triangular McKean module."""
    completed = subprocess.run(
        [
            require_executable("yosys"),
            "-q",
            "-p",
            f"read_verilog {RTL}; synth -top sc_triangular_mckean -run begin:coarse; check; stat",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=time_limit(180),
    )
    assert completed.returncode == 0, completed.stderr
