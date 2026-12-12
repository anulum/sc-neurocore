# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Wide relative exponential co-simulation

"""Verify wide exprel at numeric boundaries and in authored model equations."""

from pathlib import Path

import pytest

from sc_neurocore.compiler.equation_ir_compiler import compile_to_ir
from sc_neurocore.compiler.function_unit_hardware import emit_function_unit_verilog
from sc_neurocore.compiler.function_units import evaluate
from sc_neurocore.compiler.lut_accuracy import measure
from sc_neurocore.compiler.wide_function_accuracy import wide_error_lsb
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.engine_requirement import require_engine
from tests.test_cosim_lapicque_v2 import _lapicque_trace
from tests.test_function_lowering_atan2_cosim import _rust_trace
from tests.test_function_lowering_v2_cosim import _traces
from tests.test_function_unit_hardware import _simulate

require_engine()


@pytest.mark.parametrize(("width", "fraction"), ((33, 0), (64, 32), (64, 63)))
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
