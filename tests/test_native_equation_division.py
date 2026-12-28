# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native encoded denominator admission and catalogue replay

"""Verify native quotient admission through compiled graph replay and RTL traces."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.compiler.equation_ir_compiler import compile_to_ir, recompile_ir
from sc_neurocore.compiler.function_unit_programs import program
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.models import ConnorStevensNeuron, WangBuzsakiNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.bit_true_cosim_support import _rows, _testbench
from tests.engine_requirement import require_engine
from tests.test_cosim_brunel_wang import _rtl_trace
from tests.test_cosim_lapicque_v2 import _lapicque_trace
from tests.test_cosim_medvedev_map import _hand_schema_trace
from tests.test_cosim_resonate_and_fire import (
    _DRIVES,
    _RTL_CONFIG,
    _configured_schema,
    _q3232_rtl_trace,
)
from tests.test_function_lowering_atan2_cosim import _rust_trace
from tests.test_function_lowering_v2_cosim import _traces
from tools.host_limits import time_limit

require_engine()


def _native_rtl(
    neuron: EquationNeuron,
    module: str,
    width: int,
    fraction: int,
    lowering: str,
    record: Callable[[str, str], None] | None = None,
) -> str:
    """Replay the graph and record the verified RTL format in co-simulation evidence."""
    compiled = compile_to_ir(neuron, module, width, fraction, function_lowering=lowering)
    source = compiled.graph.to_text()
    replayed = recompile_ir(source).graph
    assert replayed.to_text() == source
    assert not replayed.verify()
    rtl = replayed.emit_sv()
    assert isinstance(rtl, str)
    label = f"Q{width - fraction}.{fraction} ({width}-bit signed), function_lowering={lowering}"
    assert rtl.splitlines().count(f"// Fixed-point: {label}") == 1
    if record is not None:
        record(f"equation.{module}", label)
    return rtl


@pytest.mark.parametrize("lowering", ("lut-v1", "v2"))
def test_native_lapicque_composite_denominators(
    lowering: str, tmp_path: Path, record_testsuite_property: Callable[[str, str], None]
) -> None:
    """Replay the RC model at Q32.32 through the first threshold attainment."""
    model = UniversalNeuron.from_schema("lapicque")
    neuron = model.to_equation_neuron()
    module = "lapicque_native"
    direct = model.to_verilog(module, data_width=64, fraction=32, function_lowering=lowering)
    native = _native_rtl(neuron, module, 64, 32, lowering, record_testsuite_property)
    # The legacy table selects -0.125 for the exponent -0.01. Preserve
    # its compatibility trace separately from the source-accurate v2 trace.
    expected = (19, 5) if lowering == "lut-v1" else (248, 69)
    for voltage, first_event in zip((5.5, 11.0, 12.0, 22.0), (None, None, *expected), strict=True):
        normal = _lapicque_trace(neuron, module, direct, voltage, 1000, tmp_path)
        replayed = _lapicque_trace(neuron, module, native, voltage, 1000, tmp_path)
        assert len(replayed) == 1000
        assert replayed == normal
        events = [index for index, row in enumerate(replayed) if row[0]]
        assert events == ([] if first_event is None else [first_event])
        assert [row[2] for row in replayed] == [
            (1 << 32) if first_event is not None and i >= first_event else 0 for i in range(1000)
        ]


@pytest.mark.parametrize("lowering", ("lut-v1", "v2"))
def test_native_resonate_and_fire_composite_denominator(
    lowering: str, record_testsuite_property: Callable[[str, str], None]
) -> None:
    """Compare quantized state and the full reset-event vector on the source drive."""
    model = UniversalNeuron(_configured_schema(_RTL_CONFIG)).to_equation_neuron()
    native = _native_rtl(
        model, "sc_resonate_and_fire_q3232", 64, 32, lowering, record_testsuite_property
    )
    direct = _q3232_rtl_trace(_RTL_CONFIG, _DRIVES, lowering)
    replayed = _q3232_rtl_trace(_RTL_CONFIG, _DRIVES, lowering, rtl=native)
    assert len(replayed) == len(_DRIVES)
    assert replayed == direct
    assert [index for index, row in enumerate(replayed) if row[2]] == [18]


@pytest.mark.parametrize("lowering", ("lut-v1", "v2"))
def test_native_brunel_wang_state_dependent_denominator(
    lowering: str, record_testsuite_property: Callable[[str, str], None]
) -> None:
    """Run the seven-edge gate protocol through the midpoint and refractory logic."""
    model = UniversalNeuron.from_schema("brunel_wang")
    module = "sc_brunel_wang"
    native = _native_rtl(
        model.to_equation_neuron(), module, 32, 16, lowering, record_testsuite_property
    )
    direct = model.to_verilog(module, data_width=32, fraction=16, function_lowering=lowering)
    normal = _rtl_trace(128, lowering, schema_rtl=direct)
    replayed = _rtl_trace(128, lowering, schema_rtl=native)
    for actual, expected in zip(replayed, normal, strict=True):
        assert len(actual) == 128
        np.testing.assert_array_equal(actual, expected)
    assert np.any(replayed[2])


def _word_trace(
    rtl: str,
    neuron: EquationNeuron,
    module: str,
    current: float,
    steps: int,
    width: int,
    fraction: int,
    tmp_path: Path,
    *,
    clocks_per_step: int = 1,
    simulation_timeout: int = 60,
    compile_timeout: int | None = None,
) -> list[list[str]]:
    """Run the generated input and state ports at the requested word geometry."""
    source, bench, binary = (tmp_path / name for name in ("top.sv", "tb.sv", "run"))
    source.write_text(rtl)
    bench.write_text(
        _testbench(neuron, module, current, steps, width, fraction, clocks_per_step=clocks_per_step)
    )
    subprocess.run(
        ["iverilog", "-g2012", "-o", str(binary), str(source), str(bench)],
        check=True,
        capture_output=True,
        timeout=time_limit(compile_timeout or (90 if clocks_per_step > 1 else 30)),
    )
    output = subprocess.run(
        ["vvp", str(binary)],
        check=True,
        text=True,
        capture_output=True,
        timeout=time_limit(simulation_timeout),
    )
    return _rows(output.stdout)


def test_native_quotient_uses_the_wide_denominator(tmp_path: Path) -> None:
    """A denominator of -256.0 is nonzero in the wide Q8.8 quotient context."""
    neuron = EquationNeuron({"v": "I / (a + a)"}, parameters={"a": -128.0}, method="map")
    module = "wide_denominator"
    rtl = _native_rtl(neuron, module, 16, 8, "v2")
    assert _word_trace(rtl, neuron, module, 64.0, 3, 16, 8, tmp_path) == [["0", "-64"]] * 3


def test_native_medvedev_selected_denominator(tmp_path: Path) -> None:
    """Retain the original fast return and state port in compiled Q32.32 traces."""
    schema = UniversalNeuron.from_schema("medvedev_map")
    model = schema.to_equation_neuron()
    module, current, steps = "medvedev_native", 2.0, 100
    native_rtl = _native_rtl(model, module, 64, 32, "v2")
    direct_rtl = schema.to_verilog(module, data_width=64, fraction=32, function_lowering="v2")
    native = _word_trace(native_rtl, model, module, current, steps, 64, 32, tmp_path)
    direct = _word_trace(direct_rtl, model, module, current, steps, 64, 32, tmp_path)
    assert len(native) == steps and native == direct
    authored = _hand_schema_trace(current, steps)
    assert [int(row[0]) for row in native] == [event for event, _ in authored]
    assert sum(int(row[0]) for row in native) == 75
    assert (
        max(
            abs(int(row[1]) / 2**32 - value)
            for row, (_, value) in zip(native, authored, strict=True)
        )
        < 0.007813
    )


@pytest.mark.parametrize(
    ("expression", "current", "expected"),
    (
        ("1 / (I + 0.5) if 1 / (2 + 2) < I <= 2 else 0", 0.75, 204),
        ("1 / (I + 0.5) if 1 / (2 + 2) < I <= 2 else 0", 0.25, 0),
        ("0 if I <= 0 or I > 1 else 1 / (I + 0.5)", 0.5, 256),
        ("0 if I <= 0 or I > 1 else 1 / (I + 0.5)", -0.5, 0),
        ("1 / (I + 0.5) if I < -1 else 0", -1.5, -256),
    ),
)
def test_native_quotient_refines_signed_branch_bounds(
    expression: str, current: float, expected: int, tmp_path: Path
) -> None:
    """Select or mask the actual quotient at encoded predicate boundaries."""
    neuron = EquationNeuron({"v": expression}, method="map")
    module = "guarded_denominator"
    rtl = _native_rtl(neuron, module, 16, 8, "v2")
    assert (
        _word_trace(rtl, neuron, module, current, 2, 16, 8, tmp_path) == [["0", str(expected)]] * 2
    )


@pytest.mark.parametrize(
    "expression",
    (
        "I / (a + (-a))",
        "I / (tiny * tiny)",
        "I / (v + 0.5)",
        "I / (tiny * exp(v))",
        "I / (1 + (a / v))",
        "I / (v - 0.5) if v >= 0.50001 else 0",
        "I / (v + 0.5) if v > 0 or v < 0 else 0",
        "I / (v + 0.5) if v > 0 else I / (v + 0.5)",
    ),
)
def test_native_quotient_refuses_ranges_containing_zero(expression: str) -> None:
    """Reject cancellation, encoded product underflow and unresolved state quotients."""
    neuron = EquationNeuron({"v": expression}, parameters={"a": 2.0, "tiny": 1 / 256}, method="map")
    with pytest.raises(ValueError, match="may encode zero"):
        compile_to_ir(neuron, function_lowering="v2")


def test_wang_buzsaki_wide_native_divisor_matches_the_authored_model(tmp_path: Path) -> None:
    """Run the original Gauss–Seidel state and event trajectory through native RTL."""
    model = UniversalNeuron.from_schema("wang_buzsaki").to_equation_neuron()
    name = "wang_buzsaki_native_divisors"
    steps, current = 20, 10.0
    native = compile_to_ir(model, name, 64, 32, function_lowering="v2")
    assert native.clocks_per_timestep == model.substeps == 50
    assert native.graph.verify() is None
    rows = _word_trace(
        native.graph.emit_sv(),
        model,
        name,
        current,
        steps,
        64,
        32,
        tmp_path,
        clocks_per_step=native.clocks_per_timestep,
        simulation_timeout=300,
    )
    direct, compiled_c = _traces(
        model, current, 64, 32, steps, rtl_clocks_per_step=50, rtl_timeout=300
    )
    assert len(rows) == steps
    assert rows == direct == compiled_c
    hand = WangBuzsakiNeuron()
    assert (
        [index for index, row in enumerate(rows) if int(row[0])]
        == [index for index in range(steps) if hand.step(current)]
        == [3, 10, 17]
    )


@pytest.mark.parametrize(
    "fraction,first,last,adaptation",
    (
        (16, -1_368_995_045, -1_368_974_361, 654),
        (32, -87_621_997_335_554, -87_621_997_315_355, 42_906_723),
    ),
)
@pytest.mark.parametrize("edge", ("below", "first", "last", "above"))
def test_dpi_reset_reaches_zero_divisor(
    fraction: int, first: int, last: int, adaptation: int, edge: str, tmp_path: Path
) -> None:
    """Reach the singular membrane state from reset without executing its next division."""
    model = UniversalNeuron.from_schema("dpi_neuron").to_equation_neuron()
    width = 2 * fraction
    unit = 1 << fraction
    drive, offset = {
        "below": (first - 1, -1),
        "first": (first, 0),
        "last": (last, 0),
        "above": (last + 1, 1),
    }[edge]
    current = drive / unit
    direct, c_model = _traces(model, current, width, fraction, 1)
    rust = _rust_trace(model, current, width, fraction, 1, tmp_path)
    assert direct == c_model == rust == [["0", str(-unit + offset), str(adaptation), "0"]]
    # With unit gain and no refractory pulse the next divisor is exactly this offset.
    assert model.parameters["i_g"] == 1.0
    with pytest.raises(
        ValueError, match=r"equation i_mem: divisor '1\.0 \+ i_mem / i_g' may encode zero"
    ):
        compile_to_ir(model, "dpi_neuron", width, fraction, function_lowering="v2")


def test_modular_cancellation_with_an_actual_zero_is_refused(tmp_path: Path) -> None:
    """Observe a genuine zero of a wrapped exponential product plus a code offset."""
    denominator = "4 * exp(-(I + 60) / 18) + 9.313225746154785e-10"
    source = EquationNeuron({"v": denominator}, method="map")
    name = "encoded_zero_divisor"
    rtl = _native_rtl(source, name, 64, 32, "v2")
    assert _lapicque_trace(source, name, rtl, -1000.0, 1, tmp_path) == [[0, 0]]
    ratio = EquationNeuron({"v": f"1 / ({denominator})"}, method="map")
    with pytest.raises(ValueError, match="may encode zero"):
        compile_to_ir(ratio, data_width=64, fraction=32, function_lowering="v2")


@pytest.mark.parametrize(
    "profile,current,steps,width",
    (
        ("wang_buzsaki", 10.0, 4, 32),
        ("connor_stevens", 100.0, 2, 32),
        ("connor_stevens", 100.0, 2, 64),
    ),
)
def test_nonlinear_catalogue_models_match_their_compiled_kernels(
    profile: str, current: float, steps: int, width: int, tmp_path: Path
) -> None:
    """Check original fixed-point integration, gating states and events with all authored divisions."""
    model = UniversalNeuron.from_schema(profile).to_equation_neuron()
    native = compile_to_ir(model, profile, width, width // 2, function_lowering="v2")
    assert native.clocks_per_timestep == model.substeps
    # The wide channel model expands to 100 clocks per sample. Run both
    # native schedules alongside the direct RTL and retain every clock and output.
    timeout = 1800 if width == 64 else 600
    with ThreadPoolExecutor(max_workers=2) as pool:
        reference = pool.submit(
            _traces,
            model,
            current,
            width,
            width // 2,
            steps,
            rtl_clocks_per_step=model.substeps,
            rtl_timeout=timeout,
        )
        clocks = steps * native.clocks_per_timestep

        def trace(rtl: str, directory: Path) -> list[list[str]]:
            """Keep every substep, including the clocks between spike observations."""
            directory.mkdir()
            return _word_trace(
                rtl,
                model,
                profile,
                current,
                clocks,
                width,
                width // 2,
                directory,
                compile_timeout=90,
                simulation_timeout=timeout,
            )

        hardware = pool.submit(trace, native.graph.emit_sv(), tmp_path / "hardware")
        ordered = trace(native.graph.emit_simulation_sv(), tmp_path / "ordered")
        baseline = hardware.result()
        direct, c_kernel = reference.result()
    assert len(baseline) == clocks
    assert all(len(row) == 1 + len(model.equations) for row in baseline)
    assert ordered == baseline
    rows = baseline[native.clocks_per_timestep - 1 :: native.clocks_per_timestep]
    assert len(rows) == steps
    assert rows == direct == c_kernel
    if profile == "connor_stevens":
        hand = ConnorStevensNeuron()
        assert [int(row[0]) for row in rows] == [hand.step(current) for _ in rows] == [1, 0]


def test_native_divisor_does_not_correlate_a_registered_product_with_live_input() -> None:
    """The residue proof requires an alpha and beta from the same input sample."""
    denominator = "1 / exprel(-(I + 35) / 10) + 4 * exp(-(I + 60) / 18)"
    model = EquationNeuron({"v": f"1 / ({denominator})"}, method="map")
    compiled = compile_to_ir(model, data_width=64, fraction=32, function_lowering="v2")
    assert compiled.graph.verify() is None
    with pytest.raises(ValueError, match="may encode zero"):
        compile_to_ir(model, data_width=64, fraction=32, function_lowering="v2", pipeline_stages=1)


@pytest.mark.parametrize(
    "denominator,rounding",
    [
        ("(exp(I) + 1.125) ** 4", "truncate"),
        ("(1 + exp(I)) ** 3", "truncate"),
        ("(1 + exp(I)) ** 4.0", "truncate"),
        ("(1 + exp(I)) ** 4", "nearest"),
        ("(1 + exp(I)) ** 4", "bankers"),
        ("(1 + exprel(I)) ** 4", "truncate"),
    ],
)
def test_fourth_power_exclusion_is_specific_to_the_proven_arithmetic(
    denominator: str, rounding: str
) -> None:
    """A nearby expression or rounding rule must provide its own proof."""
    model = EquationNeuron({"v": f"1 / ({denominator})"}, method="map")
    with pytest.raises(ValueError, match="may encode zero"):
        compile_to_ir(model, "unproved", 64, 32, rounding=rounding, function_lowering="v2")


@pytest.mark.parametrize("width", (32, 64))
def test_replay_rejects_a_changed_exponential_program(width: int) -> None:
    """A previously accepted quotient loses its finite proof when the exp output changes."""
    model = EquationNeuron({"v": "1 / (exp(I) + 1) ** 4"}, method="map")
    original = compile_to_ir(
        model, "power", width, width // 2, function_lowering="v2"
    ).graph.to_text()
    exp = program("exp", width, width // 2)
    saved = exp.output
    try:
        exp.output = exp.steps[0].name
        # The altered program now returns -1 at -1, making the divisor zero.
        assert exp.evaluate(-(1 << (width // 2))) == -(1 << (width // 2))
        with pytest.raises(ValueError, match="may encode zero"):
            compile_to_ir(model, "power", width, width // 2, function_lowering="v2")
        with pytest.raises(ValueError, match="may encode zero"):
            recompile_ir(original)
    finally:
        exp.output = saved
    assert recompile_ir(original).graph.to_text() == original


@pytest.mark.parametrize(
    "fraction,limit,drive", [(8, 64, 100), (16, 16960, 25000), (32, 1000000, 2000000)]
)
def test_clipped_recovery_map_native_replay(
    fraction: int, limit: int, drive: int, tmp_path: Path
) -> None:
    """Compare every state and spike at both encoded limits and in the interior."""
    model = UniversalNeuron.from_schema("sc_clipped_rational_recovery_map").to_equation_neuron()
    # Exercise the same two rails explicitly. The stock million-unit limit
    # requires Q32.32 and must never wrap into a smaller positive bound.
    if fraction < 32:
        model.parameters["clip_bound"] = float(limit)
    if fraction == 8:
        model.parameters["beta"] = 1 / 256
    module, width, steps = "recovery", 2 * fraction, 128
    graphs = [_native_rtl(model, module, width, fraction, mode) for mode in ("lut-v1", "v2")]
    for current in (drive, -drive, 0):
        direct, c_kernel = _traces(model, current, width, fraction, steps)
        rust = _rust_trace(model, current, width, fraction, steps, tmp_path)
        assert len(direct) == steps and direct == c_kernel == rust
        if current:
            assert int(direct[0][1]) == (limit if current > 0 else -limit) << fraction
        for rtl in graphs:
            assert (
                _word_trace(rtl, model, module, current, steps, width, fraction, tmp_path) == direct
            )


def test_clipped_map_last_safe_word(tmp_path: Path) -> None:
    """Stop one quantum below the first nonnegative Q8.8 root of 1 + 3*x."""
    model = EquationNeuron(
        {"x": "clip(I, 0, 84.99609375)", "y": "1 / (1 + 3*x)"},
        state={"x": -0.25, "y": 0.0},
        method="map",
    )
    rtl = _native_rtl(model, "recovery_edge", 16, 8, "v2")
    rows = _word_trace(rtl, model, "recovery_edge", 85, 2, 16, 8, tmp_path)
    assert rows == [["0", "21759", "1024"], ["0", "21759", "-21845"]]


@pytest.mark.parametrize(
    "expression,initial,reset,method,stages",
    [
        ("clip(I, 0, 85)", 0, False, "map", 0),
        ("clip(I, 0, 84)", 85, False, "map", 0),
        ("clip(I, 0, 84)", 0, True, "map", 0),
        ("clip(I, 0, I)", 0, False, "map", 0),
        ("clip(I, 0, 84)", 0, False, "euler", 0),
        ("clip(I, 0, 84)", 0, False, "map", 1),
    ],
)
def test_clip_bound_cannot_rule_out_zero(
    expression: str, initial: int, reset: bool, method: str, stages: int
) -> None:
    """A reachable singularity or an unproven update must still stop admission."""
    model = EquationNeuron(
        {"x": expression, "y": "1 / (1 + 3*x)"},
        state={"x": float(initial), "y": 0.0},
        threshold="I > 0",
        reset={"x": "85"} if reset else None,
        method=method,
    )
    with pytest.raises(ValueError, match="equation y: divisor .* may encode zero"):
        compile_to_ir(model, pipeline_stages=stages)


@pytest.mark.parametrize(
    "quotient",
    [
        "1 / x if x == 0 else 0",
        "1 / x if x + 1 > 0 else 0",
        "1 / x if x > min(I, -1) else 0",
        "1 / x if not (I > 0) else 0",
        "1 / (x + 1) if x < 0 else 0",
        "1 / (x - 1) if x > 1 and x < 0 else 0",
        "1 / (x - x + 0.00390625)",
    ],
)
def test_clipped_map_requires_a_resolved_proof(quotient: str) -> None:
    """Reject unsafe guards, contradictory intervals and exhausted subdivision."""
    model = EquationNeuron({"x": "clip(I, 0, 84)", "y": quotient}, method="map")
    with pytest.raises(ValueError, match="equation y: divisor .* may encode zero"):
        compile_to_ir(model)


def test_clipped_map_initial_word_is_separate(tmp_path: Path) -> None:
    """The root at -0.5 lies between the initial word and all subsequent writes."""
    model = EquationNeuron(
        {"x": "clip(I, 0, 8)", "y": "1 / (1 + 2*x)"},
        state={"x": -1.0, "y": 0.0},
        method="map",
    )
    rtl = _native_rtl(model, "gap_map", 16, 8, "v2")
    assert _word_trace(rtl, model, "gap_map", 1, 2, 16, 8, tmp_path) == [
        ["0", "256", "-256"],
        ["0", "256", "85"],
    ]
