# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Relative exponential co-simulation

"""Verify exprel at numeric boundaries and in authored model equations."""

from pathlib import Path

import pytest

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.equation_ir_compiler import compile_to_ir, recompile_ir
from sc_neurocore.compiler.function_unit_hardware import emit_function_unit_verilog
from sc_neurocore.compiler.function_unit_programs import program
from sc_neurocore.compiler.function_units import evaluate
from sc_neurocore.compiler.lut_accuracy import measure
from sc_neurocore.compiler.wide_function_accuracy import wide_error_lsb
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.bit_true_cosim_support import _c_trace, _q_input
from tests.bit_true_cosim_support import _rust_trace as _legacy_rust_trace
from tests.engine_requirement import require_engine
from tests.test_cosim_lapicque_v2 import _lapicque_trace
from tests.test_function_lowering_atan2_cosim import _rust_trace
from tests.test_function_lowering_v2_cosim import _traces
from tests.test_function_unit_hardware import _simulate
from tests.test_native_equation_division import _native_rtl, _word_trace

require_engine()


@pytest.mark.parametrize(("width", "fraction"), ((32, 30), (32, 31), (33, 0), (64, 32), (64, 63)))
def test_wide_exprel_standalone_matches_the_integer_program(
    width: int, fraction: int, tmp_path: Path
) -> None:
    """Elaborate and compare standalone RTL at the origin and outside the central series."""
    rail = (1 << (width - 1)) - 1
    scale = 1 << fraction
    codes = {-rail - 1, -1, 0, 1, rail}
    for centre in (-48 * scale, -scale // 2, scale // 2, 48 * scale):
        codes.update(code for code in range(centre - 1, centre + 2) if -rail - 1 <= code <= rail)
    operands: list[tuple[int, ...]] = [(code,) for code in sorted(codes)]
    expected = [evaluate("exprel", code, width, fraction) for (code,) in operands]
    actual = _simulate(
        tmp_path,
        emit_function_unit_verilog("exprel", data_width=width, fraction=fraction),
        width,
        operands,
    )
    assert actual == expected
    assert evaluate("exprel", 0, width, fraction) == min(scale, rail)
    assert all(wide_error_lsb("exprel", code, width, fraction) <= 1 for (code,) in operands)


def test_wide_exprel_accuracy_reports_the_encoded_bound() -> None:
    """Compare the maintained numeric inventory with the independent Decimal reference."""
    result = measure("exprel", 64, 32, "v2")
    assert result.declared_error_bound == 2**-32
    assert result.max_error <= result.declared_error_bound
    assert result.codes_evaluated > 1024


@pytest.mark.parametrize("profile", ("sc_lapicque_lif", "hodgkin_huxley", "wong_wang"))
def test_wide_exprel_catalogue_matches_compiled_kernels(profile: str, tmp_path: Path) -> None:
    """Compare wide state/event rows through real catalogue entry points."""
    model = UniversalNeuron.from_schema(profile).to_equation_neuron()
    compiled = compile_to_ir(model, "exprel_model", 64, 32, function_lowering="v2")
    assert compiled.graph.verify() is None
    assert compiled.clocks_per_timestep == model.substeps
    steps = 1 if model.substeps > 1 else 8
    # The original Hodgkin–Huxley recurrence executes 100 clocks per macro step.
    timeout = 300 if model.substeps > 1 else 60
    direct, c = _traces(
        model, 0.5, 64, 32, steps, rtl_clocks_per_step=model.substeps, rtl_timeout=max(120, timeout)
    )
    rust = _rust_trace(model, 0.5, 64, 32, steps, tmp_path)
    native = _lapicque_trace(
        model,
        "exprel_model",
        compiled.graph.emit_sv(),
        0.5,
        steps,
        tmp_path,
        clocks_per_step=compiled.clocks_per_timestep,
        simulation_timeout=timeout,
    )
    assert len(direct) == steps and direct == c == rust
    assert native == [[int(word) for word in row] for row in direct]


def test_wide_exprel_admits_a_proven_nonzero_native_divisor(tmp_path: Path) -> None:
    """Admit a full-word positive bound and refuse a format that can round it to zero."""
    model = EquationNeuron({"v": "1 / exprel(I)"}, method="map", dt=1.0)
    result = compile_to_ir(model, "exprel_ratio", 64, 32, function_lowering="v2")
    assert result.graph.verify() is None
    trace = _lapicque_trace(model, "exprel_ratio", result.graph.emit_sv(), -0.5, 3, tmp_path)
    expected = (1 << 64) // evaluate("exprel", -(1 << 31), 64, 32)
    assert trace == [[0, expected]] * 3
    with pytest.raises(ValueError, match="may encode zero"):
        compile_to_ir(model, "exprel_ratio", 64, 16, function_lowering="v2")


@pytest.mark.parametrize(
    "profile", ("hodgkin_huxley", "wang_buzsaki", "connor_stevens", "wong_wang")
)
@pytest.mark.parametrize(
    "width,lowering", ((16, "lut-v1"), (16, "v2"), (32, "lut-v1"), (32, "v2"), (64, "lut-v1"))
)
def test_catalogue_exprel_quotients_replay(
    profile: str, width: int, lowering: str, tmp_path: Path
) -> None:
    """Check every newly admitted graph against independent RTL and available mirrors."""
    model = UniversalNeuron.from_schema(profile).to_equation_neuron()
    fraction = width // 2
    if width == 16 and profile != "wang_buzsaki":
        reason = (
            "parameter dt=0.0001 rounds to zero.*parameter a=270.0 outside"
            if profile == "wong_wang"
            else "time step dt/6=.*rounds to zero"
        )
        for emit in (compile_to_ir, compile_to_verilog):
            with pytest.raises(ValueError, match=reason):
                emit(model, "rate", width, fraction, function_lowering=lowering)
        return
    module = "rate"
    steps = 12 if profile == "wong_wang" else 1
    current = 0.5
    native = _native_rtl(model, module, width, fraction, lowering)
    replay = _word_trace(
        native,
        model,
        module,
        current,
        steps,
        width,
        fraction,
        tmp_path,
        clocks_per_step=model.substeps,
        simulation_timeout=600,
    )
    assert len(replay) == steps
    assert all(len(row) == 1 + len(model.equations) for row in replay)
    if lowering == "v2":
        direct, c_model = _traces(
            model,
            current,
            width,
            fraction,
            steps,
            rtl_clocks_per_step=model.substeps,
            rtl_timeout=600,
        )
        assert (
            replay
            == direct
            == c_model
            == _rust_trace(model, current, width, fraction, steps, tmp_path)
        )
    else:
        rtl = compile_to_verilog(model, module, width, fraction, function_lowering=lowering)
        assert replay == _word_trace(
            rtl,
            model,
            module,
            current,
            steps,
            width,
            fraction,
            tmp_path,
            clocks_per_step=model.substeps,
            simulation_timeout=600,
        )
        if width <= 32:
            word = _q_input(current, width, fraction)
            assert replay == _c_trace(
                model, module, word, steps, width, fraction, tmp_path, function_lowering=lowering
            )
            assert replay == _legacy_rust_trace(
                model, module, word, steps, width, fraction, tmp_path, function_lowering=lowering
            )


@pytest.mark.parametrize("name,divisor", (("exp", "(1 + exp(I)) ** 4"), ("exprel", "exprel(I)")))
def test_changed_q88_program_loses_divisor_proof(name: str, divisor: str) -> None:
    """Replay must invalidate even a warm proof if the output wire changes."""
    model = EquationNeuron({"v": f"1 / ({divisor})"}, method="map")
    original = compile_to_ir(model, "rate", 16, 8, function_lowering="v2").graph.to_text()
    unit = program(name, 16, 8)
    saved = unit.output
    try:
        unit.output = unit.steps[0].name
        assert unit.evaluate(0) == 0
        with pytest.raises(ValueError, match="may encode zero"):
            recompile_ir(original)
    finally:
        unit.output = saved
    assert recompile_ir(original).graph.to_text() == original


@pytest.mark.parametrize("lowering", ("lut-v1", "v2"))
def test_small_fraction_exprel_quotient_stays_refused(lowering: str) -> None:
    """A small output scale can lose the positive tail to quantisation."""
    model = EquationNeuron({"v": "1 / exprel(I)"}, method="map")
    with pytest.raises(ValueError, match="may encode zero"):
        compile_to_ir(model, "rate", 16, 3, function_lowering=lowering)


def test_lut_fourth_power_zero_is_not_a_valid_native_divisor() -> None:
    """At Q4.4 and I=0 the fourth power of two wraps to zero."""
    model = EquationNeuron({"v": "1 / (1 + exp(I)) ** 4"}, method="map")
    with pytest.raises(ValueError, match="may encode zero"):
        compile_to_ir(model, "rate", 8, 4, function_lowering="lut-v1")
