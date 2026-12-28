# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Signed-minimum equation compiler parity

"""Execute generated RTL and native kernels at the signed word boundary."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler import compile_to_ir, compile_to_verilog
from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.neurons.equation_builder import EquationNeuron
from tests.bit_true_cosim_support import _c_main, _rows, _rust_main, _testbench
from tests.engine_requirement import require_engine
from tests.test_function_lowering_atan2_cosim import _rust_trace
from tests.test_function_lowering_v2_cosim import _traces
from tools.host_limits import time_limit

FORMATS = [(8, 4), (16, 12), (16, 8), (32, 16)]


def _command(tmp: Path, *command: str) -> str:
    """Run a real tool and retain its diagnostics in case the test fails."""
    result = subprocess.run(
        command, cwd=tmp, capture_output=True, text=True, timeout=time_limit(120), check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def _model(width: int, frac: int, literal: bool) -> EquationNeuron:
    """Use the same signed word in a derivative, denominator and all spike expressions."""
    minimum = -(1 << (width - frac - 1))
    signed = f"- (-(+({minimum}.0)))" if literal else "bound"
    return EquationNeuron(
        equations={"v": f"0.5 + ({signed})", "q": f"I / ({signed})", "e": "0", "r": "0"},
        parameters={} if literal else {"bound": float(minimum)},
        state={"v": 0.0, "q": 0.0, "e": float(minimum), "r": 0.0},
        threshold=f"e <= ({signed})",
        reset={"e": "0", "r": signed},
        spike_value=signed,
        dt=0.5,
    )


def _event_testbench(neuron: EquationNeuron, width: int, frac: int, drive: float = 2.0) -> str:
    """Observe the committed graded spike as well as all state outputs."""
    return (
        _testbench(neuron, "boundary", drive, 4, width, frac)
        .replace("wire spike_out;", f"wire spike_out; wire signed [{width - 1}:0] grade;")
        .replace(".spike_out(spike_out),", ".spike_out(spike_out), .spike_value_out(grade),")
        .replace('$display("%0d ', '$display("%0d %0d ')
        .replace("$unsigned(spike_out),", "$unsigned(spike_out), $signed(grade),")
    )


def _expected(width: int, frac: int, overflow: str) -> list[list[str]]:
    """Calculate exact per-step signed words and events directly with integers."""
    minimum = -(1 << (width - 1))
    scale = 1 << frac
    drift = (minimum + scale // 2) // 2
    quotient = (2 * scale * scale) // abs(minimum)
    assert quotient % 2 == 0
    state = 0
    rows: list[list[str]] = []
    for step in range(1, 5):
        state += drift
        if overflow == "saturate":
            state = max(minimum, state)
        else:
            state = ((state - minimum) % (1 << width)) + minimum
        words = (
            int(step == 1),
            minimum if step == 1 else 0,
            state,
            -step * quotient // 2,
            0,
            minimum,
        )
        rows.append([str(word) for word in words])
    return rows


def _rtl_rows(tmp: Path, filename: str, source: str) -> list[list[str]]:
    """Simulate one emitted SystemVerilog implementation with Icarus."""
    (tmp / filename).write_text(source, encoding="utf-8")
    _command(tmp, "iverilog", "-g2012", "-s", "tb_boundary", "-o", "sim", filename, "tb.sv")
    return _rows(_command(tmp, "vvp", "sim"))


def _native_rows(
    tmp: Path,
    neuron: EquationNeuron,
    width: int,
    frac: int,
    rounding: str,
    overflow: str,
    *,
    drive: float = 2.0,
) -> tuple[list[list[str]], list[list[str]]]:
    """Execute C with UB sanitisation and Rust with checked arithmetic."""
    c = generate_bittrue_kernel_from_neuron(
        neuron, "boundary", data_width=width, fraction=frac, rounding=rounding, overflow=overflow
    )
    drive_word = round(drive * (1 << frac))
    c_main = _c_main(neuron, "boundary", drive_word, 4, width)
    c_main = c_main.replace('"%d ', '"%d %d ', 1).replace(
        "spike, ", "spike, (int)st.spike_value_out, ", 1
    )
    (tmp / "boundary.c").write_text(c + "\n" + c_main, encoding="utf-8")
    _command(
        tmp,
        "gcc",
        "-O2",
        "-fsanitize=undefined",
        "-fno-sanitize-recover=all",
        "-o",
        "c-run",
        "boundary.c",
    )
    rust = generate_bittrue_kernel_from_neuron(
        neuron,
        "boundary",
        data_width=width,
        fraction=frac,
        language="rust",
        rounding=rounding,
        overflow=overflow,
    )
    rust_main = (
        _rust_main(neuron, "boundary", drive_word, 4, width)
        .replace("spike_out: 0", "spike_out: 0, spike_value_out: 0")
        .replace('"{} ', '"{} {} ', 1)
        .replace("spike, ", "spike, st.spike_value_out, ", 1)
    )
    (tmp / "boundary.rs").write_text(
        "#![allow(non_snake_case, dead_code, unused)]\n" + rust + "\n" + rust_main,
        encoding="utf-8",
    )
    _command(tmp, "rustc", "-C", "overflow-checks=on", "-o", "rust-run", "boundary.rs")
    return _rows(_command(tmp, "./c-run")), _rows(_command(tmp, "./rust-run"))


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("iverilog", "vvp", "gcc", "rustc")),
    reason="RTL/C/Rust parity requires Icarus, GCC and rustc",
)
@pytest.mark.parametrize(("width", "frac"), FORMATS)
@pytest.mark.parametrize("rounding", ["truncate", "nearest"])
@pytest.mark.parametrize("overflow", ["saturate", "wrap"])
@pytest.mark.parametrize("literal", [True, False], ids=["literal", "parameter"])
def test_signed_minimum_matches_integer_oracle(
    tmp_path: Path, width: int, frac: int, rounding: str, overflow: str, literal: bool
) -> None:
    """Compare both RTL emitters, C and Rust to exact steps including the graded spike."""
    require_engine()
    neuron = _model(width, frac, literal)
    expected = _expected(width, frac, overflow)
    (tmp_path / "tb.sv").write_text(_event_testbench(neuron, width, frac), encoding="utf-8")
    direct = compile_to_verilog(
        neuron, "boundary", width, frac, rounding=rounding, overflow=overflow
    )
    ir = compile_to_ir(neuron, "boundary", width, frac, rounding=rounding, overflow=overflow)
    assert _rtl_rows(tmp_path, "direct.sv", direct) == expected
    assert _rtl_rows(tmp_path, "native.sv", ir.graph.emit_sv()) == expected
    c, rust = _native_rows(tmp_path, neuron, width, frac, rounding, overflow)
    assert c == rust == expected


@pytest.mark.parametrize(("width", "frac"), FORMATS)
@pytest.mark.parametrize("rounds_to_min", [False, True])
def test_native_division_admits_only_the_nonzero_side_of_the_lowest_word(
    width: int, frac: int, rounds_to_min: bool
) -> None:
    """Use the quantised signed comparison when proving a dynamic divisor nonzero."""
    require_engine()
    limit = float(-(1 << (width - frac - 1)))
    if rounds_to_min:
        limit += 0.25 / (1 << frac)
    safe = EquationNeuron({"v": f"I / v if v <= ({limit!r}) else 0.0"}, method="map")
    assert compile_to_ir(safe, "boundary", width, frac).graph.emit_sv()
    for comparison in (">", ">="):
        other_side = EquationNeuron(
            {"v": f"I / v if v {comparison} ({limit!r}) else 0.0"}, method="map"
        )
        with pytest.raises(ValueError, match="may encode zero"):
            compile_to_ir(other_side, "boundary", width, frac)


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("iverilog", "vvp", "gcc", "rustc")),
    reason="RTL/C/Rust parity requires Icarus, GCC and rustc",
)
def test_wide_quotient_wraps_at_the_signed_intermediate_limit(tmp_path: Path) -> None:
    """Check that the mathematically positive quotient narrows to zero in each backend."""
    require_engine()
    width, frac = 32, 31
    neuron = EquationNeuron(
        {"v": f"((-1.0) + (-1.0)) / ({-(2.0**-frac)!r})"},
        state={"v": 0.0},
        threshold="v > 0.0",
        spike_value="0.0",
        dt=0.5,
    )
    (tmp_path / "tb.sv").write_text(
        _event_testbench(neuron, width, frac, drive=0.0), encoding="utf-8"
    )
    expected = [["0", "0", "0"]] * 4
    direct = compile_to_verilog(neuron, "boundary", width, frac)
    assert _rtl_rows(tmp_path, "direct.sv", direct) == expected
    native = compile_to_ir(neuron, "boundary", width, frac)
    assert _rtl_rows(tmp_path, "native.sv", native.graph.emit_sv()) == expected
    c, rust = _native_rows(tmp_path, neuron, width, frac, "truncate", "saturate", drive=0.0)
    assert c == rust == expected


@pytest.mark.parametrize(("width", "frac"), [(56, 55), (64, 63), (64, 32)])
def test_positive_endpoint_cannot_alias_signed_minimum(
    tmp_path: Path, width: int, frac: int
) -> None:
    """Refuse the sign bit as a positive step and execute the preceding binary64 value."""
    require_engine()
    upper = float(1 << (width - frac - 1))
    neuron = EquationNeuron(equations={"v": "I"}, state={"v": 0.0}, dt=upper, method="euler")
    with pytest.raises(ValueError, match="Overflow: dt="):
        compile_to_ir(neuron, "boundary", width, frac, function_lowering="v2")
    for language in ("c", "rust"):
        with pytest.raises(ValueError, match="Overflow: dt="):
            generate_bittrue_kernel_from_neuron(
                neuron,
                "boundary",
                data_width=width,
                fraction=frac,
                language=language,
                function_lowering="v2",
            )

    neuron.dt = math.nextafter(upper, 0.0)
    expected = [["0", str(int(neuron.dt * (1 << frac)) // 2)]]
    direct, c = _traces(neuron, 0.5, width, frac, 1)
    rust = _rust_trace(neuron, 0.5, width, frac, 1, tmp_path)
    ir = compile_to_ir(neuron, "boundary", width, frac, function_lowering="v2")
    bench = _testbench(neuron, "boundary", 0.5, 1, width, frac)
    (tmp_path / "tb.sv").write_text(bench, encoding="utf-8")
    native = _rtl_rows(tmp_path, "native.sv", ir.graph.emit_sv())
    assert direct == c == rust == native == expected
