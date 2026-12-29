# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestAllPrecisionPairs from former test_adaptive_runtime_precision.py

"""Check each precision pair for compilation, unsafe divisors and signed reset behaviour."""

from __future__ import annotations

import subprocess
from pathlib import Path

from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.compiler.adaptive_runtime_precision import PRECISION_PAIRS
from sc_neurocore.compiler.adaptive_runtime_precision import compile_adaptive_precision
import pytest
from tests.adaptive_runtime_precision_support import lif_neuron as lif_neuron
from tests.adaptive_runtime_precision_support import normalized_lif as normalized_lif
from tools.host_limits import time_limit


class TestAllPrecisionPairs:
    """Verify all canonical LP/HP pairs from PRECISION_PAIRS."""

    @pytest.mark.parametrize(
        "lp_hp",
        PRECISION_PAIRS,
        ids=[f"Q{lp[0] - lp[1]}.{lp[1]}_to_Q{hp[0] - hp[1]}.{hp[1]}" for lp, hp in PRECISION_PAIRS],
    )
    def test_canonical_pair_compiles(
        self,
        normalized_lif: EquationNeuron,
        lp_hp: tuple[tuple[int, int], tuple[int, int]],
        tmp_path: Path,
    ) -> None:
        """Each canonical LP/HP pair must compile without error."""
        (lp_w, lp_f), (hp_w, hp_f) = lp_hp
        v = compile_adaptive_precision(
            normalized_lif,
            module_name="sc_lif_test",
            lp_width=lp_w,
            lp_frac=lp_f,
            hp_width=hp_w,
            hp_frac=hp_f,
        )
        assert "module sc_lif_test_lp" in v
        assert "module sc_lif_test_hp" in v
        assert v.count("endmodule") == 3
        rtl = tmp_path / "pair.sv"
        rtl.write_text(v, encoding="utf-8")
        subprocess.run(
            ["iverilog", "-g2012", "-tnull", str(rtl)], check=True, timeout=time_limit(30)
        )

    @pytest.mark.parametrize(("width", "fraction"), [(8, 7), (16, 15)])
    def test_low_precision_zero_divisor_refuses_the_pair(
        self, lif_neuron: EquationNeuron, width: int, fraction: int
    ) -> None:
        """An admissible high-precision path cannot rescue a zero LP time constant."""
        with pytest.raises(ValueError, match=rf"divisor 'tau_m' encodes zero in Q1\.{fraction}"):
            compile_adaptive_precision(lif_neuron, lp_width=width, lp_frac=fraction)

    @pytest.mark.parametrize("mode", ["lut-v1", "v2"])
    def test_signed_reset_matches_high_precision_state(
        self, lif_neuron: EquationNeuron, mode: str, tmp_path: Path
    ) -> None:
        """Check the signed wrapper and high-precision state during and after reset."""
        rtl = compile_adaptive_precision(lif_neuron, "trial", function_lowering=mode)
        bench = """
module tb;
    reg clk = 0, rst_n = 0;
    wire signed [31:0] v_out;
    wire spike_out, use_hp;
    trial dut(.clk(clk), .rst_n(rst_n), .I_t(32'sd0), .v_out(v_out),
              .spike_out(spike_out), .use_hp(use_hp));
    always #5 clk = ~clk;
    initial begin
        repeat (3) begin
            @(posedge clk); #1;
            $display("%0d %0d %0d", v_out, dut.hp_v_out, spike_out);
            rst_n = 1;
        end
        $finish(0);
    end
endmodule
"""
        source = tmp_path / "signed_reset.sv"
        binary = tmp_path / "signed_reset"
        source.write_text(rtl + "\n" + bench, encoding="utf-8")
        subprocess.run(
            ["iverilog", "-g2012", "-s", "tb", "-o", str(binary), str(source)],
            check=True,
            timeout=time_limit(30),
        )
        output = subprocess.check_output(["vvp", str(binary)], text=True, timeout=time_limit(30))
        rest = -65 * (1 << 16)
        assert output.splitlines() == [f"{rest} {rest} 0"] * 3

    @pytest.mark.parametrize(
        ("lp_width", "lp_frac", "hp_width", "hp_frac"),
        [(16, 8, 32, 16), (8, 4, 16, 4), (8, 7, 16, 4), (8, 4, 16, 12)],
    )
    def test_telemetry_tracks_the_same_signed_input(
        self, lp_width: int, lp_frac: int, hp_width: int, hp_frac: int, tmp_path: Path
    ) -> None:
        """Check the LP input, hysteresis and delayed HP output across both signed rails."""
        model = EquationNeuron({"v": "I"}, method="map")
        rtl = compile_adaptive_precision(model, "trial", lp_width, lp_frac, hp_width, hp_frac)
        half = 1 << (hp_frac - 1)
        limit = 1 << (hp_width - 1)
        drives = [half, -half, -1, 1, limit - 1, -limit, 0, 0]
        samples = tmp_path / "inputs.hex"
        samples.write_text("".join(f"{word % (2 * limit):x}\n" for word in drives))
        bench = f"""
module tb;
    reg clk = 0, rst_n = 0;
    reg signed [{hp_width - 1}:0] I_t;
    reg [{hp_width - 1}:0] inputs [0:{len(drives) - 1}];
    wire signed [{hp_width - 1}:0] v_out;
    wire spike_out, use_hp;
    integer k;
    trial dut(.*);
    always #5 clk = ~clk;
    initial begin
        $readmemh("inputs.hex", inputs);
        #23; rst_n=1;
        for (k=0; k<{len(drives)}; k=k+1) begin
            I_t=inputs[k]; @(posedge clk); #1;
            $display("%0d %0d %0d %0d", dut.lp_I_t, dut.lp_v_out, v_out, use_hp);
        end
        $finish(0);
    end
endmodule
"""
        source = tmp_path / "telemetry.sv"
        source.write_text(rtl + "\n" + bench, encoding="utf-8")
        binary = tmp_path / "telemetry"
        subprocess.run(
            ["iverilog", "-g2012", "-s", "tb", "-o", str(binary), str(source)],
            check=True,
            timeout=time_limit(30),
        )
        trace = subprocess.check_output(
            ["vvp", str(binary)], cwd=tmp_path, text=True, timeout=time_limit(30)
        )
        maximum = (1 << (lp_width - 1)) - 1
        expected = []
        previous_hp = previous_lp = active = 0
        for word in drives:
            scaled = (word * (1 << lp_frac)) // (1 << hp_frac)
            low = min(maximum, max(-maximum - 1, scaled))
            if abs(previous_lp) > int(0.8 * maximum):
                active = 1
            elif abs(previous_lp) < int(0.5 * maximum):
                active = 0
            expected.append(f"{low} {low} {previous_hp} {active}")
            previous_hp, previous_lp = word, low
        assert trace.splitlines() == expected
