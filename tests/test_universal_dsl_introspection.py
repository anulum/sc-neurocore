# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestIntrospection from former test_universal_dsl.py

"""Focused suite: TestIntrospection from former test_universal_dsl.py."""

from __future__ import annotations

from sc_neurocore.neurons.universal_dsl import (
    UniversalNeuron,
)
from sc_neurocore.compiler.equation_compiler import compile_to_verilog


class TestIntrospection:
    """Test introspection methods."""

    def test_name(self) -> None:
        """Check that ``name`` returns the schema's model name."""
        neuron = UniversalNeuron.from_schema("fitzhugh_nagumo")
        assert neuron.name == "FitzHugh-Nagumo"

    def test_doi(self) -> None:
        """Check that ``doi`` returns the Izhikevich publication DOI."""
        neuron = UniversalNeuron.from_schema("izhikevich")
        assert neuron.doi == "10.1109/TNN.2003.820440"

    def test_list_state_variables(self) -> None:
        """Check that Hindmarsh-Rose lists its three state variables."""
        neuron = UniversalNeuron.from_schema("hindmarsh_rose")
        assert set(neuron.list_state_variables()) == {"x", "y", "z"}

    def test_list_parameters(self) -> None:
        """Check that Hindmarsh-Rose lists its ``b``, ``r`` and ``s`` parameters."""
        neuron = UniversalNeuron.from_schema("hindmarsh_rose")
        params = neuron.list_parameters()
        assert "b" in params
        assert "r" in params
        assert "s" in params

    def test_list_equations(self) -> None:
        """Check that FitzHugh-Nagumo lists both equations with the exact cube."""
        neuron = UniversalNeuron.from_schema("fitzhugh_nagumo")
        eqs = neuron.list_equations()
        assert "v" in eqs
        assert "w" in eqs
        # ``v * v * v`` (exact IEEE cube), not ``v ** 3`` — matches the hand model's RHS.
        assert "v * v * v" in eqs["v"]

    def test_repr(self) -> None:
        """Check that the representation names the class and the model."""
        neuron = UniversalNeuron.from_schema("lif")
        r = repr(neuron)
        assert "UniversalNeuron" in r
        assert "LIF" in r

    def test_extensions_property(self) -> None:
        """Check that AdEx exposes its integrator options among the extensions."""
        neuron = UniversalNeuron.from_schema("adex")
        ext = neuron.extensions
        assert "integrator_options" in ext

    def test_to_equation_neuron(self) -> None:
        """Check that a universal neuron converts to an ``EquationNeuron``."""
        from sc_neurocore.neurons.equation_builder import EquationNeuron

        neuron = UniversalNeuron.from_schema("lif")
        eq_neuron = neuron.to_equation_neuron()
        assert isinstance(eq_neuron, EquationNeuron)

    def test_to_verilog_sanitizes_default_module_name(self) -> None:
        """The module is named after the model, and the options reach the compiler."""
        neuron = UniversalNeuron.from_schema("fitzhugh_nagumo")
        verilog = neuron.to_verilog(data_width=24, fraction=12)
        assert "module sc_fitzhugh_nagumo" in verilog
        assert verilog == compile_to_verilog(
            neuron.to_equation_neuron(),
            module_name="sc_fitzhugh_nagumo",
            data_width=24,
            fraction=12,
        )
        assert verilog != neuron.to_verilog()
