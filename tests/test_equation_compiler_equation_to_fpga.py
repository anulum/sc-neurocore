# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — TestEquationToFPGA from former test_equation_compiler.py

"""Focused suite: TestEquationToFPGA from former test_equation_compiler.py."""

from __future__ import annotations

import pytest

from sc_neurocore.compiler.equation_compiler import (
    compile_to_verilog,
    equation_to_fpga,
)
from sc_neurocore.neurons.equation_builder import (
    EquationNeuron,
    from_equations,
)
from sc_neurocore.neurons.equation_refusals import EquationRefusal
from tests.equation_compiler_support import (
    UNIT_REGISTRY,
)


class TestEquationToFPGA:
    """The one-line equation-to-FPGA path."""

    def test_one_liner(self) -> None:
        """One call gives a spiking neuron and its module."""
        neuron, verilog = equation_to_fpga(
            "dv/dt = -(v - E_L)/tau_m + I/C",
            threshold="v > -50",
            reset="v = -65",
            params=dict(E_L=-65, tau_m=10, C=1),
            init=dict(v=-65),
            module_name="oneliner_lif",
        )
        assert isinstance(neuron, EquationNeuron)
        assert "module oneliner_lif" in verilog
        # Python neuron still works
        spikes = sum(neuron.step(I=30.0) for _ in range(200))
        assert spikes > 0

    def test_multi_eq_one_liner(self) -> None:
        """Several equations give a register per variable."""
        neuron, verilog = equation_to_fpga(
            "dv/dt = -(v - v_rest) / tau + I",
            "dw/dt = (v - w) / tau_w",
            params={"v_rest": 0.0, "tau": 10.0, "tau_w": 100.0},
            init={"v": 0.0, "w": 0.0},
            module_name="two_var",
        )
        assert "v_reg" in verilog
        assert "w_reg" in verilog

    def test_strict_units_one_liner_export_path(self) -> None:
        """The strict-units path names its constants."""
        neuron, verilog = equation_to_fpga(
            "dv/dt = (-(v - E_L) + R * I) / tau_m",
            threshold="v > v_threshold",
            reset="v = v_reset",
            params={
                "E_L": -65.0 * UNIT_REGISTRY.millivolt,
                "R": 100e6 * UNIT_REGISTRY.ohm,
                "tau_m": 10.0 * UNIT_REGISTRY.millisecond,
            },
            init={"v": -65.0 * UNIT_REGISTRY.millivolt},
            constants={
                "v_threshold": -50.0 * UNIT_REGISTRY.millivolt,
                "v_reset": -65.0 * UNIT_REGISTRY.millivolt,
            },
            dt=1.0 * UNIT_REGISTRY.millisecond,
            module_name="strict_oneliner_lif",
            data_width=64,
            fraction=32,
            units="strict",
            input_unit=1.0 * UNIT_REGISTRY.nanoampere,
        )
        assert "module strict_oneliner_lif" in verilog
        assert "P_V_THRESHOLD" in verilog
        assert str(neuron.get_state()["v"].units) == "millivolt"


@pytest.mark.parametrize("mode", ["lut-v1", "v2"])
def test_fpga_function_program_matches_registered_compiler(mode: str) -> None:
    """Pass the requested arithmetic through unchanged while preserving the default."""
    equation = "dv/dt = exp(I) - v"
    model, rtl = equation_to_fpga(equation, module_name="decay", dt=1.0, function_lowering=mode)
    assert rtl == compile_to_verilog(model, "decay", function_lowering=mode)
    _, default = equation_to_fpga(equation, module_name="decay", dt=1.0)
    assert (default == rtl) == (mode == "v2")
    assert model.step(I=0.0) == 0
    assert model.get_state()["v"] == 1.0


def test_fpga_function_program_rejects_implicit_fallback() -> None:
    """The tables do not hand an expression to the function units, and a mode must be known."""
    equation = "dv/dt = softplus(I) - v"
    with pytest.raises(ValueError, match="function_lowering='v2'"):
        equation_to_fpga(equation, function_lowering="lut-v1")
    with pytest.raises(ValueError, match="function_lowering"):
        equation_to_fpga(equation, function_lowering="unrecognised")
    _, rtl = equation_to_fpga(equation)
    assert "v2 function unit: softplus" in rtl


def test_a_model_without_a_reset_can_count_crossings() -> None:
    """The named event rule reaches the neuron and its module alike."""
    equations = ("dv/dt = v - v**3 / 3 - w + I", "dw/dt = 0.08 * (v + 0.7 - 0.8 * w)")
    start = {"v": -1.0, "w": -0.5}
    events = {}
    modules = {}
    for detection in ("level", "crossing"):
        model, modules[detection] = equation_to_fpga(
            *equations, threshold="v > 1.0", init=start, module_name="wave", detection=detection
        )
        assert model.detection == detection
        expected = from_equations(*equations, threshold="v > 1.0", init=start, detection=detection)
        assert modules[detection] == compile_to_verilog(expected, "wave")
        above = [False]
        events[detection] = 0
        for _ in range(3000):
            events[detection] += model.step(I=0.5)
            above.append(model.get_state()["v"] > 1.0)
        upward = sum(now and not before for before, now in zip(above, above[1:]))
        assert events[detection] == (upward if detection == "crossing" else sum(above))
    assert 1 < events["crossing"] < events["level"]
    assert modules["crossing"] != modules["level"]
    _, unnamed = equation_to_fpga(*equations, threshold="v > 1.0", init=start, module_name="wave")
    assert unnamed == modules["level"]


def test_an_unknown_event_rule_is_refused() -> None:
    """A misspelt rule does not fall back to counting every step."""
    with pytest.raises(EquationRefusal, match="detection must be one of"):
        equation_to_fpga("dv/dt = I - v", threshold="v > 1.0", detection="edge")
