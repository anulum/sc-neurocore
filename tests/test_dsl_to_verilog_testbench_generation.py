# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTestbenchGeneration from former test_dsl_to_verilog.py

"""Focused suite: TestTestbenchGeneration from former test_dsl_to_verilog.py."""

from __future__ import annotations

import pytest
from sc_neurocore.compiler.equation_compiler import (
    generate_testbench,
)
from sc_neurocore.neurons.universal_dsl import (
    UniversalNeuron,
)
from tests.dsl_to_verilog_support import (
    _SIMPLE_MODELS,
)


class TestTestbenchGeneration:
    """Test automatic testbench generation."""

    @pytest.mark.parametrize("model_name", _SIMPLE_MODELS)
    def test_testbench_generates(self, model_name: str) -> None:
        """A testbench is generated with a dump and spike count."""
        neuron = UniversalNeuron.from_schema(model_name)
        bits = 16 if model_name == "izhikevich" else 8
        eq_neuron = neuron.to_equation_neuron()
        module_name = f"sc_{model_name}"
        tb = generate_testbench(
            eq_neuron, module_name=module_name, data_width=2 * bits, fraction=bits
        )

        assert f"module tb_{module_name}" in tb
        assert "$dumpfile" in tb
        assert "spike_count" in tb
        assert "$finish" in tb

    @pytest.mark.parametrize("model_name", _SIMPLE_MODELS)
    def test_testbench_has_state_monitors(self, model_name: str) -> None:
        """The testbench monitors each state variable."""
        neuron = UniversalNeuron.from_schema(model_name)
        bits = 16 if model_name == "izhikevich" else 8
        eq_neuron = neuron.to_equation_neuron()
        tb = generate_testbench(
            eq_neuron, module_name=f"sc_{model_name}", data_width=2 * bits, fraction=bits
        )

        for var in neuron.list_state_variables():
            assert f"{var}_out" in tb
