# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestEquationToFPGA from former test_equation_compiler.py

"""Focused suite: TestEquationToFPGA from former test_equation_compiler.py."""

from __future__ import annotations

import pytest

from sc_neurocore.compiler.equation_compiler import (
    compile_to_verilog,
    equation_to_fpga,
)
from sc_neurocore.neurons.equation_builder import (
    EquationNeuron,
)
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
            fraction=16,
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
    assert (default == rtl) == (mode == "lut-v1")
    assert model.step(I=0.0) == 0
    assert model.get_state()["v"] == 1.0


def test_fpga_function_program_rejects_implicit_fallback() -> None:
    """A structured-only expression requires an explicit opt-in and a valid mode."""
    equation = "dv/dt = softplus(I) - v"
    with pytest.raises(ValueError, match="function_lowering='v2'"):
        equation_to_fpga(equation)
    with pytest.raises(ValueError, match="function_lowering"):
        equation_to_fpga(equation, function_lowering="unrecognised")
    _, rtl = equation_to_fpga(equation, function_lowering="v2")
    assert "v2 function unit: softplus" in rtl
