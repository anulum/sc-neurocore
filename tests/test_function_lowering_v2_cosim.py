# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — function lowering v2 through the compiler: RTL, bit-true kernel and reference agree

"""Whole-neuron co-simulation of ``function_lowering="v2"``.

A map neuron ``v = f(I)`` is compiled with :func:`compile_to_verilog` and with
:func:`generate_bittrue_kernel_from_neuron`, both with ``function_lowering="v2"``,
driven with constant inputs in Icarus Verilog and gcc, and compared bit for bit
with each other and with the integer reference
(:func:`sc_neurocore.compiler.function_units.evaluate`). An Euler neuron with a
transcendental drift checks the unit inside the accumulate path. The cases skip
when Icarus Verilog or gcc is absent.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

from sc_neurocore.compiler import function_units as fu
from sc_neurocore.compiler.c_fixed_emitter import emit_c_fixed_expr
from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.compiler.verilog_compiler_config import Q88
from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.compiler.verilog_compiler import compile_to_verilog
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from tests.bit_true_cosim_support import HAS_COSIM, _c_main, _q_input, _rows, _testbench
from tools.host_limits import time_limit

_EXPRESSIONS = {
    "exp": "exp(I)",
    "log": "log(I)",
    "sqrt": "sqrt(I)",
    "sin": "sin(I)",
    "cos": "cos(I)",
    "sigmoid": "sigmoid(I)",
    "tanh": "tanh(I)",
    "cosh": "cosh(I)",
    "sinh": "sinh(I)",
    "exprel": "exprel(I)",
    "cbrt": "I ** (1.0 / 3.0)",
    "arctan": "arctan(I)",
    "erf": "erf(I)",
    "log1p": "log1p(I)",
    "expm1": "expm1(I)",
    "tan": "tan(I)",
    "floor": "floor(I)",
    "sign": "sign(I)",
    "round": "round(I)",
    "heaviside": "heaviside(I, 0.25)",
}
_POSITIVE = {"log", "sqrt", "cbrt", "log1p"}


@pytest.mark.parametrize("dw,fr", [(16, 8), (32, 16)])
@pytest.mark.parametrize("current", [0.25, 2.0, 9.0])
def test_half_power_rtl_and_kernel_match_the_sqrt_unit(
    dw: int, fr: int, current: float, tmp_path: Path
) -> None:
    """The half power reaches real RTL, C and Rust with an independent square-root oracle."""
    from tests.test_function_lowering_atan2_cosim import _rust_trace

    model = EquationNeuron({"v": "I ** 0.5"}, method="map", dt=1.0)
    rtl, c = _traces(model, current, dw, fr, 3)
    expected = fu.evaluate("sqrt", _q_input(current, dw, fr), dw, fr)
    rust = _rust_trace(model, current, dw, fr, 3, tmp_path)
    assert len(rtl) == 3 and rtl == c == rust
    assert [int(row[1]) for row in rtl] == [expected] * 3


def test_half_power_emitters_and_contract_select_the_square_root() -> None:
    """C, Rust, Verilog and the hardware receipt distinguish half and third powers."""
    q = Q88(function_lowering="v2")
    for language in ("c", "rust"):
        half = emit_c_fixed_expr("x ** 0.5", {}, {}, q, lang=language)
        assert half == emit_c_fixed_expr("sqrt(x)", {}, {}, q, lang=language)
        assert half != emit_c_fixed_expr("x ** (1.0 / 3.0)", {}, {}, q, lang=language)

    def verilog(expression: str) -> str:
        """Compile a real map model through the public Verilog entry point."""
        neuron = EquationNeuron({"v": expression}, method="map", dt=1.0)
        source = compile_to_verilog(neuron, "m", function_lowering="v2")
        return source[source.index("\nmodule ") :]

    assert verilog("I ** 0.5") == verilog("sqrt(I)")
    assert verilog("I ** 0.5") != verilog("I ** (1.0 / 3.0)")
    contract = hardware_numeric_contract(
        EquationNeuron({"v": "I ** 0.5"}, method="map"),
        QFormat.from_string("Q8.8"),
        function_lowering="v2",
    )
    assert [unit.function for unit in contract.function_units] == ["sqrt"]
    assert contract.lookup_tables == ()


def _traces(
    neuron: EquationNeuron,
    x: float,
    dw: int,
    fr: int,
    steps: int,
    *,
    rtl_clocks_per_step: int = 1,
    rtl_timeout: int = 120,
) -> tuple[list[list[str]], list[list[str]]]:
    """Compare complete numeric traces and propagate simulator or sanitizer failures."""
    module = "fu_v2"
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        (tmp / f"{module}.v").write_text(
            compile_to_verilog(neuron, module, dw, fr, function_lowering="v2")
        )
        (tmp / "tb.v").write_text(
            _testbench(neuron, module, x, steps, dw, fr, clocks_per_step=rtl_clocks_per_step)
        )
        subprocess.run(
            [
                "iverilog",
                "-g2012",
                "-o",
                str(tmp / "sim"),
                str(tmp / f"{module}.v"),
                str(tmp / "tb.v"),
            ],
            check=True,
            capture_output=True,
            timeout=time_limit(120),
        )
        rtl = _rows(
            subprocess.run(
                ["vvp", str(tmp / "sim")],
                check=True,
                capture_output=True,
                text=True,
                timeout=time_limit(rtl_timeout),
            ).stdout
        )
        assert len(rtl) == steps, "incomplete or nonnumeric RTL trace"
        kernel = generate_bittrue_kernel_from_neuron(
            neuron, module, data_width=dw, fraction=fr, function_lowering="v2"
        )
        (tmp / f"{module}.c").write_text(
            kernel + "\n" + _c_main(neuron, module, _q_input(x, dw, fr), steps, dw)
        )
        subprocess.run(
            [
                "gcc",
                "-O2",
                "-fsanitize=undefined",
                "-fno-sanitize-recover=all",
                "-o",
                str(tmp / "k"),
                str(tmp / f"{module}.c"),
            ],
            check=True,
            capture_output=True,
            timeout=time_limit(120),
        )
        c = _rows(
            subprocess.run(
                [str(tmp / "k")], check=True, capture_output=True, text=True, timeout=time_limit(60)
            ).stdout
        )
    assert len(c) == steps, "incomplete C trace"
    return rtl, c


@pytest.mark.skipif(not HAS_COSIM, reason="Icarus Verilog / gcc not available")
class TestMapNeurons:
    """Each unit as a map neuron: RTL = kernel = reference."""

    @pytest.mark.parametrize(
        ("dw", "fr"), [(16, 8), (16, 12), (32, 16)], ids=["Q8.8", "Q4.12", "Q16.16"]
    )
    @pytest.mark.parametrize("function", sorted(_EXPRESSIONS))
    def test_unit_output(self, function: str, dw: int, fr: int) -> None:
        """For inputs across the format, the neuron outputs the reference unit's code."""
        neuron = EquationNeuron(
            equations={"v": _EXPRESSIONS[function]}, state={"v": 0.0}, dt=1.0, method="map"
        )
        top = min(20.0, (1 << (dw - fr - 1)) - 1.0)
        inputs = [0.3, 1.7, top] if function in _POSITIVE else [-top, -1.25, 0.0, 0.0625, 2.5, top]
        for x in inputs:
            rtl, c = _traces(neuron, x, dw, fr, 2)
            additional = (_q_input(0.25, dw, fr),) if function == "heaviside" else ()
            expected = fu.evaluate(
                function, _q_input(x, dw, fr), dw, fr, additional_inputs=additional
            )
            assert int(rtl[-1][1]) == expected, f"RTL {function}({x}) at Q{dw - fr}.{fr}"
            assert rtl == c, f"kernel differs from RTL for {function}({x})"


@pytest.mark.skipif(not HAS_COSIM, reason="Icarus Verilog / gcc not available")
def test_euler_neuron_with_units_in_the_drift() -> None:
    """An Euler neuron whose drift uses tanh and exp runs bit-identically in RTL and kernel."""
    neuron = from_equations(
        "dv/dt = 0.2*(tanh(v) - v) + 0.05*exp(-v) + I", init=dict(v=0.0), dt=0.5
    )
    rtl, c = _traces(neuron, 0.75, 16, 8, 40)
    assert len(rtl) == 40
    assert rtl == c


def test_function_units_are_the_default() -> None:
    """Without ``function_lowering`` the RTL is the v2 RTL, byte for byte."""
    neuron = EquationNeuron(equations={"v": "tanh(I)"}, state={"v": 0.0}, dt=1.0, method="map")
    assert compile_to_verilog(neuron, "m") == compile_to_verilog(
        neuron, "m", function_lowering="v2"
    )
    assert "v2 function unit" in compile_to_verilog(neuron, "m")
    assert "v2 function unit" not in compile_to_verilog(neuron, "m", function_lowering="lut-v1")


def test_unknown_lowering_is_refused() -> None:
    """A lowering name outside ``lut-v1``/``v2`` is refused by the format."""
    neuron = EquationNeuron(equations={"v": "tanh(I)"}, state={"v": 0.0}, dt=1.0, method="map")
    with pytest.raises(ValueError, match="function_lowering must be one of"):
        compile_to_verilog(neuron, "m", function_lowering="v3")


def test_sinh_needs_v2() -> None:
    """``sinh`` has no lut-v1 table and is refused there with the remedy named."""
    neuron = EquationNeuron(equations={"v": "sinh(I)"}, state={"v": 0.0}, dt=1.0, method="map")
    with pytest.raises(ValueError, match="needs function_lowering='v2'"):
        compile_to_verilog(neuron, "m", function_lowering="lut-v1")


def test_wide_words_are_refused_for_v2() -> None:
    """A function without a wide implementation keeps an explicit refusal."""
    neuron = EquationNeuron(equations={"v": "softplus(I)"}, state={"v": 0.0}, dt=1.0, method="map")
    with pytest.raises(ValueError, match="no wide v2 unit for 'softplus'"):
        compile_to_verilog(neuron, "m", 64, 32, function_lowering="v2")
