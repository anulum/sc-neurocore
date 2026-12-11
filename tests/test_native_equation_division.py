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
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.compiler.equation_ir_compiler import compile_to_ir, recompile_ir
from sc_neurocore.neurons.equation_builder import EquationNeuron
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

require_engine()


def _native_rtl(
    neuron: EquationNeuron, module: str, width: int, fraction: int, lowering: str
) -> str:
    """Compile, replay and verify a native graph before emitting its RTL."""
    compiled = compile_to_ir(neuron, module, width, fraction, function_lowering=lowering)
    source = compiled.graph.to_text()
    replayed = recompile_ir(source).graph
    assert replayed.to_text() == source
    assert not replayed.verify()
    rtl = replayed.emit_sv()
    assert isinstance(rtl, str)
    return rtl


@pytest.mark.parametrize("lowering", ("lut-v1", "v2"))
def test_native_lapicque_composite_denominators(lowering: str, tmp_path: Path) -> None:
    """Replay the RC model at Q32.32 through the first threshold attainment."""
    model = UniversalNeuron.from_schema("lapicque")
    neuron = model.to_equation_neuron()
    module = "lapicque_native"
    direct = model.to_verilog(module, data_width=64, fraction=32, function_lowering=lowering)
    native = _native_rtl(neuron, module, 64, 32, lowering)
    for voltage, first_event in ((11.0, None), (12.0, 248), (22.0, 69)):
        normal = _lapicque_trace(neuron, module, direct, voltage, 1000, tmp_path)
        replayed = _lapicque_trace(neuron, module, native, voltage, 1000, tmp_path)
        assert len(replayed) == 1000
        assert replayed == normal
        events = [index for index, row in enumerate(replayed) if row[0]]
        assert len(events) <= 1
        if lowering == "v2":
            assert events == ([] if first_event is None else [first_event])


@pytest.mark.parametrize("lowering", ("lut-v1", "v2"))
def test_native_resonate_and_fire_composite_denominator(lowering: str) -> None:
    """Compare quantized state and the full reset-event vector on the source drive."""
    model = UniversalNeuron(_configured_schema(_RTL_CONFIG)).to_equation_neuron()
    native = _native_rtl(model, "sc_resonate_and_fire_q3232", 64, 32, lowering)
    direct = _q3232_rtl_trace(_RTL_CONFIG, _DRIVES, lowering)
    replayed = _q3232_rtl_trace(_RTL_CONFIG, _DRIVES, lowering, rtl=native)
    assert len(replayed) == len(_DRIVES)
    assert replayed == direct
    assert [index for index, row in enumerate(replayed) if row[2]] == [18]


@pytest.mark.parametrize("lowering", ("lut-v1", "v2"))
def test_native_brunel_wang_state_dependent_denominator(lowering: str) -> None:
    """Run the seven-edge gate protocol through the midpoint and refractory logic."""
    model = UniversalNeuron.from_schema("brunel_wang")
    module = "sc_brunel_wang"
    native = _native_rtl(model.to_equation_neuron(), module, 32, 16, lowering)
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
) -> list[list[str]]:
    """Run the generated input and state ports at the requested word geometry."""
    source, bench, binary = (tmp_path / name for name in ("top.sv", "tb.sv", "run"))
    source.write_text(rtl)
    bench.write_text(_testbench(neuron, module, current, steps, width, fraction))
    subprocess.run(
        ["iverilog", "-g2012", "-o", str(binary), str(source), str(bench)],
        check=True,
        capture_output=True,
        timeout=30,
    )
    output = subprocess.run(
        ["vvp", str(binary)], check=True, text=True, capture_output=True, timeout=60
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
