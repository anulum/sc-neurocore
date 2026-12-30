# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — wide fixed-point transcendental compiler parity

"""Exercise wide transcendental units through generated equation datapaths."""

from __future__ import annotations

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from math import isqrt
from pathlib import Path

import pytest

from sc_neurocore.compiler import compile_to_ir
from sc_neurocore.compiler.function_unit_hardware import emit_function_unit_verilog
from sc_neurocore.compiler.function_unit_ir import emit_c
from sc_neurocore.compiler.function_unit_programs import program
from sc_neurocore.compiler.function_units import evaluate
from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.compiler.lut_accuracy import measure
from sc_neurocore.compiler.verilog_compiler import compile_to_verilog
from sc_neurocore.compiler.wide_function_accuracy import wide_error_lsb
from sc_neurocore.compiler.wide_function_units import FUNCTIONS as WIDE_FUNCTIONS
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.models import MorrisLecarNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.bit_true_cosim_support import HAS_COSIM, _q_input, _rows, _testbench
from tests.engine_requirement import require_engine
from tests.test_cosim_lapicque_v2 import _lapicque_trace
from tests.test_function_lowering_atan2_cosim import _rust_trace
from tests.test_function_lowering_v2_cosim import _EXPRESSIONS, _traces
from tests.test_function_unit_hardware import _simulate
from tools.host_limits import time_limit

require_engine()


@pytest.mark.parametrize(
    ("function", "current"),
    [
        ("cbrt", -2147483648.0),
        ("cbrt", -0.125),
        ("cbrt", 0.0),
        ("cbrt", 25.5),
        ("cosh", -2147483648.0),
        ("cosh", -0.375),
        ("cosh", 0.0),
        ("cosh", 1.625),
        ("cosh", 48.0),
        ("exp", 21.375),
        ("exp", -12.75),
        ("exprel", 0.0),
        ("exprel", 2**-30),
        ("exprel", -2147483648.0),
        ("exprel", 19.375),
        ("exprel", 48.0),
        ("log", -2147483648.0),
        ("log", 0.0),
        ("log", 2**-32),
        ("log", 0.875),
        ("log", 1.5),
        ("log", 1073741824.0),
        ("sigmoid", -2147483648.0),
        ("sigmoid", -(2**-30)),
        ("sigmoid", 0.0),
        ("sigmoid", 3.25),
        ("sin", -2147483648.0),
        ("sin", 3.25),
        ("sqrt", -2147483648.0),
        ("sqrt", 0.0),
        ("sqrt", 2**-32),
        ("sqrt", 2.0),
        ("sqrt", 1073741824.5),
        ("cos", 123456789.125),
        ("cos", 1.625),
        ("tanh", -24.0),
        ("tanh", 0.0),
        ("tanh", 2**-30),
        ("tanh", 0.875),
    ],
)
def test_wide_equation_program_matches_compiled_targets(
    function: str, current: float, tmp_path: Path
) -> None:
    """Emit a clocked Q32.32 map in both Verilog routes and run the shared unit in C/Rust."""
    neuron = EquationNeuron({"v": _EXPRESSIONS[function]}, state={"v": 0.0}, dt=1.0, method="map")
    compiled = compile_to_ir(neuron, "wide", 64, 32, function_lowering="v2")
    compiled.graph.verify()
    testbench = tmp_path / "tb.sv"
    testbench.write_text(_testbench(neuron, "wide", current, 2, 64, 32))
    code = _q_input(current, 64, 32)
    expected = evaluate(function, code, 64, 32)
    direct, c_model = _traces(neuron, current, 64, 32, 2)
    rust_model = _rust_trace(neuron, current, 64, 32, 2, tmp_path)
    assert direct == c_model == rust_model == [["0", str(expected)]] * 2
    hdl = compile_to_verilog(neuron, "wide", 64, 32, function_lowering="v2")
    assert f"v2 function unit: {function}" in hdl
    for name, rtl in (("direct", hdl), ("native", compiled.graph.emit_sv())):
        source, executable = tmp_path / f"{name}.sv", tmp_path / name
        source.write_text(rtl)
        _run(
            [
                "iverilog",
                "-g2012",
                "-s",
                "tb_wide",
                "-o",
                str(executable),
                str(source),
                str(testbench),
            ]
        )
        assert _rows(_run(["vvp", str(executable)])) == [["0", str(expected)]] * 2

    unit = program(function, 64, 32)
    for language in ("c", "rust"):
        executable = tmp_path / language
        statements, arrays, output = emit_c(unit, "wide", "input", language)
        assert arrays == {}
        if language == "c":
            source = tmp_path / "transcendental.c"
            source.write_text(
                "#include <stdint.h>\n#include <limits.h>\n#include <stdio.h>\nint main(void){\n"
                + f"int64_t input = {_c_input(code)};\n"
                + "\n".join(statements)
                + f'\nprintf("%lld\\n", (long long){output});\nreturn 0;\n}}'
            )
            _run(
                [
                    "gcc",
                    "-O2",
                    "-fsanitize=undefined",
                    "-fno-sanitize-recover=all",
                    str(source),
                    "-o",
                    str(executable),
                ]
            )
        else:
            source = tmp_path / "transcendental.rs"
            source.write_text(
                f"fn main() {{\nlet input: i64 = {code};\n"
                + "\n".join(statements)
                + f'\nprintln!("{{}}", {output});\n}}'
            )
            _run(["rustc", "-C", "overflow-checks=on", "-O", str(source), "-o", str(executable)])
        assert int(_run([str(executable)])) == expected


@pytest.mark.parametrize("function", ("cbrt", "sqrt"))
@pytest.mark.parametrize(
    ("width", "fraction"), ((32, 30), (32, 31), (33, 0), (40, 15), (64, 32), (64, 63))
)
def test_wide_root_standalone_exact_rounding(
    function: str, width: int, fraction: int, tmp_path: Path
) -> None:
    """Compare emitted RTL and the signed program with an independent half-LSB reference."""
    rail = 1 << (width - 1)
    codes = {-rail, -rail + 1, -2, -1, 0, 1, 2, rail - 2, rail - 1}
    # A radicand of the form n * (n + 1) lies closest to the boundary between two results.
    middle = isqrt((rail - 1) << fraction)
    for root in (3, middle // 2, middle - 1, middle):
        code = root * (root + 1) >> fraction
        codes.update(near for near in range(code - 1, code + 2) if near < rail)
    unit = program(function, width, fraction)
    operands: list[tuple[int, ...]] = [(code,) for code in sorted(codes)]
    expected = [unit.evaluate(code) for (code,) in operands]
    actual = _simulate(
        tmp_path,
        emit_function_unit_verilog(function, data_width=width, fraction=fraction),
        width,
        operands,
    )
    assert actual == expected
    assert all(wide_error_lsb(function, code, width, fraction) <= 0.5 for code in codes)


@pytest.mark.skipif(not HAS_COSIM, reason="iverilog and gcc are required for the reference trace")
@pytest.mark.parametrize("fraction", (30, 31))
@pytest.mark.parametrize("function", sorted(WIDE_FUNCTIONS))
def test_fractional_32_bit_words_run_in_the_wide_units(function: str, fraction: int) -> None:
    """Compile Q2.30 and Q1.31, which the 64-bit units refuse, and hold RTL and kernel together."""
    neuron = EquationNeuron({"v": _EXPRESSIONS[function]}, method="map", dt=1.0)
    for current in (-0.8125, 0.3125):
        code = _q_input(current, 32, fraction)
        expected = evaluate(function, code, 32, fraction)
        direct, c_model = _traces(neuron, current, 32, fraction, 2)
        assert direct == c_model == [["0", str(expected)]] * 2
        assert wide_error_lsb(function, code, 32, fraction) <= 1.0


@pytest.mark.parametrize(("function", "cutoff"), (("sigmoid", 48), ("tanh", 24)))
@pytest.mark.parametrize(
    ("width", "fraction"), ((32, 30), (32, 31), (33, 0), (64, 32), (64, 54), (64, 55), (64, 63))
)
def test_wide_activation_checks_signed_rails_and_dividend_split(
    function: str, cutoff: int, width: int, fraction: int, tmp_path: Path
) -> None:
    """Compare emitted RTL with the shared activation and an independent Decimal reference."""
    rail, scale = 1 << (width - 1), 1 << fraction
    codes = {-rail, -rail + 1, -2, -1, 0, 1, 2, rail - 2, rail - 1}
    for center in (-cutoff * scale, -scale, scale, cutoff * scale):
        codes.update(code for code in range(center - 1, center + 2) if -rail <= code < rail)
    operands: list[tuple[int, ...]] = [(code,) for code in sorted(codes)]
    unit = program(function, width, fraction)
    expected = [unit.evaluate(code) for (code,) in operands]
    actual = _simulate(
        tmp_path,
        emit_function_unit_verilog(function, data_width=width, fraction=fraction),
        width,
        operands,
    )
    assert actual == expected
    assert all(wide_error_lsb(function, code, width, fraction) <= 1.0 for code in codes)


@pytest.mark.parametrize(("function", "current"), (("sigmoid", -1.0), ("tanh", 0.875)))
def test_wide_activation_split_dividend_matches_compiled_targets(
    function: str, current: float, tmp_path: Path
) -> None:
    """Exercise the extended quotient through the public Q1.63 equation paths."""
    neuron = EquationNeuron({"v": _EXPRESSIONS[function]}, method="map", dt=1.0)
    direct, c_model = _traces(neuron, current, 64, 63, 2)
    rust = _rust_trace(neuron, current, 64, 63, 2, tmp_path)
    code = _q_input(current, 64, 63)
    expected = evaluate(function, code, 64, 63)
    assert direct == c_model == rust == [["0", str(expected)]] * 2


@pytest.mark.parametrize(("width", "fraction"), ((32, 30), (33, 0), (64, 32), (64, 61), (64, 63)))
def test_wide_log_standalone_tracks_binary_reduction_and_domain(
    width: int, fraction: int, tmp_path: Path
) -> None:
    """Compare the wide standalone logarithm with the clipped Decimal reference."""
    rail = 1 << (width - 1)
    codes = {-rail, -1, 0, 1, 2, rail - 1}
    for power in (0, fraction, width - 2):
        base = 1 << power
        for center in (base, isqrt(2 * base**2)):
            codes.update(code for code in range(center - 2, center + 3) if -rail <= code < rail)
    operands: list[tuple[int, ...]] = [(code,) for code in sorted(codes)]
    expected = [evaluate("log", code, width, fraction) for (code,) in operands]
    assert expected[:3] == [-rail] * 3
    actual = _simulate(
        tmp_path,
        emit_function_unit_verilog("log", data_width=width, fraction=fraction),
        width,
        operands,
    )
    assert actual == expected
    assert all(wide_error_lsb("log", code, width, fraction) <= 1.0 for code in codes)


@pytest.mark.parametrize(
    ("profile", "current", "steps"),
    (
        ("dpi_neuron", 5.0, 512),
        ("medvedev_map", 2.0, 100),
    ),
)
def test_wide_log_preserves_authored_state_and_event_trace(
    profile: str, current: float, steps: int, tmp_path: Path
) -> None:
    """Execute both log-dependent recurrences and retain the DPI division refusal."""
    model = UniversalNeuron.from_schema(profile).to_equation_neuron()
    direct, c_model = _traces(model, current, 64, 32, steps)
    rust = _rust_trace(model, current, 64, 32, steps, tmp_path)
    assert len(direct) == steps and direct == c_model == rust
    events = [index for index, row in enumerate(direct) if int(row[0])]
    if profile == "dpi_neuron":
        assert events
        first = events[0]
        assert int(direct[first][3]) == 2 << 32
        assert 0 < int(direct[first + 1][3]) < 2 << 32
        with pytest.raises(ValueError, match=r"equation i_mem: divisor .* may encode zero"):
            compile_to_ir(model, profile, 64, 32, function_lowering="v2")
    else:
        assert len(events) == 75


@pytest.mark.parametrize(
    ("profile", "function", "current"),
    (
        ("aihara_map", "sigmoid", 0.375),
        ("sc_adaptive_threshold_map", "sigmoid", -0.25),
        ("sc_chaotic_map", "sigmoid", 0.625),
        ("sigmoid_rate", "sigmoid", 0.5),
        ("terman_wang", "tanh", -0.375),
    ),
)
def test_wide_activation_preserves_catalogue_trace(
    profile: str, function: str, current: float, tmp_path: Path
) -> None:
    """Replay authored Q32.32 states and events in native/direct RTL and compiled C/Rust."""
    neuron = UniversalNeuron.from_schema(profile).to_equation_neuron()
    steps = 32
    hdl = compile_to_verilog(neuron, profile, 64, 32, function_lowering="v2")
    assert f"v2 function unit: {function}" in hdl
    native = compile_to_ir(neuron, profile, 64, 32, function_lowering="v2")
    native.graph.verify()
    native_rows = _lapicque_trace(
        neuron,
        profile,
        native.graph.emit_sv(),
        current,
        steps,
        tmp_path,
        clocks_per_step=native.clocks_per_timestep,
    )
    direct, c_model = _traces(neuron, current, 64, 32, steps)
    rust = _rust_trace(neuron, current, 64, 32, steps, tmp_path)
    assert len(direct) == steps and direct == c_model == rust
    assert native_rows == [[int(value) for value in row] for row in direct]


@pytest.mark.parametrize(
    ("width", "fraction"), ((32, 30), (32, 31), (33, 0), (64, 0), (64, 32), (64, 62), (64, 63))
)
def test_wide_cosh_standalone_matches_decimal_at_symmetric_edges(
    width: int, fraction: int, tmp_path: Path
) -> None:
    """Check symmetry, reduction boundaries and saturation against an independent reference."""
    rail, scale = 1 << (width - 1), 1 << fraction
    magnitudes = {0, 1, 2, rail - 1}
    for center in (round(0.34657359027997265 * scale), scale, 21 * scale, 48 * scale):
        magnitudes.update(code for code in range(center - 2, center + 3) if 0 <= code < rail)
    codes = sorted({-rail} | {sign * code for sign in (-1, 1) for code in magnitudes})
    expected = [evaluate("cosh", code, width, fraction) for code in codes]
    actual = _simulate(
        tmp_path,
        emit_function_unit_verilog("cosh", data_width=width, fraction=fraction),
        width,
        [(code,) for code in codes],
    )
    assert actual == expected
    assert actual[0] == rail - 1
    assert actual[1:] == actual[:0:-1]
    assert all(wide_error_lsb("cosh", code, width, fraction) <= 1.0 for code in codes)


def test_wide_morris_lecar_preserves_authored_spike_train(tmp_path: Path) -> None:
    """Replay unmodified Morris–Lecar dynamics in four generated Q32.32 implementations."""
    profile, current, steps = "morris_lecar", 100.0, 160
    model = UniversalNeuron.from_schema(profile).to_equation_neuron()
    native = compile_to_ir(model, profile, 64, 32, function_lowering="v2")
    native.graph.verify()
    source_path = tmp_path / "morris.sv"
    testbench = tmp_path / "morris_tb.sv"
    executable = tmp_path / "morris_vvp"
    source_path.write_text(native.graph.emit_sv())
    testbench.write_text(
        _testbench(
            model, profile, current, steps, 64, 32, clocks_per_step=native.clocks_per_timestep
        )
    )
    _run(
        [
            "iverilog",
            "-g2012",
            "-s",
            f"tb_{profile}",
            "-o",
            str(executable),
            str(source_path),
            str(testbench),
        ]
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        native_trace = pool.submit(_run, ["vvp", str(executable)], reference_seconds=180)
        rust_trace = pool.submit(_rust_trace, model, current, 64, 32, steps, tmp_path)
        direct, c_model = _traces(model, current, 64, 32, steps)
        rust, native_rows = rust_trace.result(), _rows(native_trace.result())
    assert len(direct) == steps and direct == c_model == rust == native_rows
    source = MorrisLecarNeuron()
    native_events = [index for index, row in enumerate(native_rows) if int(row[0])]
    source_events = [index for index in range(steps) if source.step(current)]
    assert native_events == source_events == [140]


_requires_verilator = pytest.mark.skipif(
    shutil.which("verilator") is None, reason="verilator is required"
)


def _verilator_trace(rtl: str, stimulus: str, name: str, tmp_path: Path) -> list[list[str]]:
    """Compile and run a generated SystemVerilog design with default optimization."""
    source, bench, obj = (tmp_path / name for name in ("graph.sv", "tb.sv", "obj"))
    source.write_text(rtl)
    bench.write_text(stimulus)
    top = f"tb_{name}"
    _run(
        [
            "verilator",
            "--binary",
            "--timing",
            "-Wno-fatal",
            "--top-module",
            top,
            "--Mdir",
            str(obj),
            str(source),
            str(bench),
        ],
        reference_seconds=180,
    )
    return _rows(_run([str(obj / f"V{top}")]))


@_requires_verilator
@pytest.mark.skipif(not HAS_COSIM, reason="iverilog and gcc are required for the reference trace")
def test_wide_morris_lecar_matches_optimized_verilator(tmp_path: Path) -> None:
    """Compare native SystemVerilog to the direct RTL and generated C over 160 steps."""
    profile, current, steps = "morris_lecar", 100.0, 160
    model = UniversalNeuron.from_schema(profile).to_equation_neuron()
    native = compile_to_ir(model, profile, 64, 32, function_lowering="v2")
    stimulus = _testbench(
        model, profile, current, steps, 64, 32, clocks_per_step=native.clocks_per_timestep
    )
    rows = _verilator_trace(native.graph.emit_sv(), stimulus, profile, tmp_path)
    direct, c_model = _traces(model, current, 64, 32, steps)
    assert len(rows) == steps and rows == direct == c_model


@_requires_verilator
@pytest.mark.skipif(not HAS_COSIM, reason="iverilog and gcc are required for the reference trace")
def test_medvedev_q1616_matches_optimized_verilator(tmp_path: Path) -> None:
    """Keep the signed 64-bit product shifts inside the authored fast return."""
    profile, current, steps = "medvedev_map", 2.0, 100
    model = UniversalNeuron.from_schema(profile).to_equation_neuron()
    native = compile_to_ir(model, profile, 32, 16, function_lowering="v2")
    stimulus = _testbench(
        model, profile, current, steps, 32, 16, clocks_per_step=native.clocks_per_timestep
    )
    rows = _verilator_trace(native.graph.emit_sv(), stimulus, profile, tmp_path)
    direct, c_model = _traces(model, current, 32, 16, steps)
    assert len(rows) == steps and rows == direct == c_model
    assert sum(int(row[0]) for row in rows) == 75


@_requires_verilator
@pytest.mark.skipif(shutil.which("circt-opt") is None, reason="circt-opt is required")
@pytest.mark.parametrize("function", ("tanh", "cosh"))
def test_wide_circt_shifts_match_optimized_verilator(function: str, tmp_path: Path) -> None:
    """Execute signed wide shifts after the real CIRCT export in optimized Verilator."""
    current, name = -1.5, "wide_circt"
    neuron = EquationNeuron({"v": _EXPRESSIONS[function]}, method="map", dt=1.0)
    native = compile_to_ir(neuron, name, 64, 32, function_lowering="v2")
    mlir = tmp_path / "graph.mlir"
    mlir.write_text(native.graph.emit_mlir())
    rtl = _run(
        [
            "circt-opt",
            str(mlir),
            "--lower-seq-to-sv=disable-reg-randomization",
            "--canonicalize",
            "--export-verilog",
            "-o",
            str(tmp_path / "lowered.mlir"),
        ]
    )
    stimulus = _testbench(
        neuron, name, current, 2, 64, 32, clocks_per_step=native.clocks_per_timestep
    )
    code = evaluate(function, _q_input(current, 64, 32), 64, 32)
    assert _verilator_trace(rtl, stimulus, name, tmp_path) == [["0", str(code)]] * 2


def test_connor_stevens_wide_cube_root_matches_generated_kernels(tmp_path: Path) -> None:
    """Compare the authored macro step through the direct RTL and two compiled kernels."""
    model = UniversalNeuron.from_schema("connor_stevens").to_equation_neuron()
    native = compile_to_ir(model, "connor_stevens", 64, 32, function_lowering="v2")
    assert native.clocks_per_timestep == model.substeps
    # Compare the same 100-clock macro step across independent simulators
    # and kernels. Rust uses unoptimized arithmetic with overflow checks.
    with ThreadPoolExecutor(max_workers=2) as pool:
        rust_trace = pool.submit(
            _rust_trace, model, 0.5, 64, 32, 1, tmp_path, opt_level=0, compile_timeout=360
        )
        reference = pool.submit(
            _traces, model, 0.5, 64, 32, 1, rtl_clocks_per_step=model.substeps, rtl_timeout=900
        )
        rows = _lapicque_trace(
            model,
            "connor_stevens",
            native.graph.emit_sv(),
            0.5,
            1,
            tmp_path,
            clocks_per_step=native.clocks_per_timestep,
            simulation_timeout=900,
        )
        rtl, c_model = reference.result()
        rust = rust_trace.result()
    assert len(rtl) == 1 and rtl == c_model == rust
    assert rows == [[int(code) for code in rtl[0]]]
    with pytest.raises(ValueError, match=r"equation b: divisor .* may encode zero"):
        compile_to_ir(model, "connor_stevens", 64, 32, rounding="bankers", function_lowering="v2")


@pytest.mark.parametrize(
    ("profile", "current"),
    (
        ("adaptive_threshold_if", 0.375),
        ("amari_field", -0.5),
        ("amari_field", 0.5),
        ("lapicque", 48.0),
        ("resonate_fire", 0.875),
    ),
)
def test_wide_catalogue_model_matches_generated_kernels(
    profile: str, current: float, tmp_path: Path
) -> None:
    """Exercise the migrated model's stored state and event predicate at Q32.32."""
    neuron = UniversalNeuron.from_schema(profile).to_equation_neuron()
    rtl, c_model = _traces(neuron, current, 64, 32, 32)
    rust_model = _rust_trace(neuron, current, 64, 32, 32, tmp_path)
    assert len(rtl) == 32
    assert rtl == c_model == rust_model
    if profile == "lapicque":
        assert sum(int(row[0]) for row in rtl) == 1


def test_wide_signed_minimum_literal_matches_all_targets(tmp_path: Path) -> None:
    """Preserve the signed minimum when literals initialise or feed a wide kernel."""
    minimum = -2147483648.0
    neuron = EquationNeuron(
        {"v": "sin(-2147483648.0)", "w": "p"},
        parameters={"p": minimum},
        state={"v": minimum, "w": minimum},
        dt=1.0,
        method="map",
    )
    code = -(1 << 63)
    expected = evaluate("sin", code, 64, 32)
    rtl, c_model = _traces(neuron, 0.0, 64, 32, 2)
    rust_model = _rust_trace(neuron, 0.0, 64, 32, 2, tmp_path)
    assert rtl == c_model == rust_model == [["0", str(expected), str(code)]] * 2


@pytest.mark.parametrize(("width", "fraction"), ((65, 32), (64, 64)))
def test_wide_bit_true_kernel_refuses_unsupported_geometry(width: int, fraction: int) -> None:
    """Fail before emitting even a map that does not use a transcendental function."""
    neuron = EquationNeuron({"v": "I"}, method="map", dt=1.0)
    for language in ("c", "rust"):
        with pytest.raises(ValueError, match="data_width <= 64 and fraction < data_width"):
            generate_bittrue_kernel_from_neuron(
                neuron,
                data_width=width,
                fraction=fraction,
                language=language,
                function_lowering="v2",
            )


def _c_input(code: int) -> str:
    """Use the standard C constant for the minimum signed 64-bit operand."""
    return "INT64_MIN" if code == -(1 << 63) else f"{code}LL"


def _run(command: list[str], *, reference_seconds: int = 120) -> str:
    """Execute a generated-program tool and surface any diagnostic."""
    result = subprocess.run(
        command, text=True, capture_output=True, timeout=time_limit(reference_seconds), check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize(
    "function", ("cos", "cosh", "exp", "log", "sigmoid", "sin", "sqrt", "tanh")
)
@pytest.mark.parametrize(("width", "fraction"), ((64, 0), (64, 32), (64, 63)))
def test_wide_report_compares_codes_before_float_conversion(
    function: str, width: int, fraction: int
) -> None:
    """Use the full signed input span and assert the stated one-LSB bound."""
    result = measure(function, width, fraction, "v2")
    assert not result.exhaustive
    assert result.codes_evaluated > 1024
    assert result.input_min == -(1 << (width - 1)) / (1 << fraction)
    if function == "cosh" and fraction == width - 1:
        assert result.max_error == 0
    else:
        assert 0 < result.max_error <= result.resolution
    assert result.declared_error_bound == result.resolution


def test_wide_unit_rejects_codes_beyond_both_signed_rails() -> None:
    """Check the two legal extremes and their immediate out-of-domain neighbours."""
    limit = 1 << 63
    assert evaluate("exp", -limit, 64, 32) == 0
    assert evaluate("exp", limit - 1, 64, 32) == limit - 1
    for code in (-limit - 1, limit):
        with pytest.raises(ValueError, match="exp input code outside signed 64-bit domain"):
            evaluate("exp", code, 64, 32)


def test_wide_measurement_refuses_a_miswired_unit_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a unit that returns the input and recover after restoring its output.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restore the cached integer program after the wiring fault.
    """
    from sc_neurocore.compiler.wide_function_units import wide_program

    unit = wide_program("exp", 41, 17)
    measure.cache_clear()
    with monkeypatch.context() as fault:
        fault.setattr(unit, "output", unit.steps[0].name)
        assert evaluate("exp", 0, 41, 17) == 0
        with pytest.raises(ValueError, match="exp measurement exceeds its declared 1 LSB bound"):
            measure("exp", 41, 17, "v2")
    assert evaluate("exp", 0, 41, 17) == 1 << 17
    restored = measure("exp", 41, 17, "v2")
    assert restored.max_error <= restored.resolution
