# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTranscendentalStatements from former test_bit_true_kernel.py

"""Focused suite: TestTranscendentalStatements from former test_bit_true_kernel.py."""

from __future__ import annotations

from sc_neurocore.compiler.intelligence.bit_true_kernel import (
    generate_bittrue_kernel,
    generate_bittrue_kernel_from_neuron,
)
from sc_neurocore.neurons.equation_builder import (
    EquationNeuron,
    from_equations,
)


class TestTranscendentalStatements:
    """Cover the table and unit statements of the derivative and the threshold."""

    def test_simple_rust_lut_and_input(self) -> None:
        """Check the Rust table declaration, input argument and LUT statement for ``tanh``."""
        code = generate_bittrue_kernel(
            "sc_th", {"v": "tanh(v) + I"}, language="rust", function_lowering="lut-v1"
        )
        assert "const _tanh_lut0: [i16;" in code  # rust table declaration
        assert ", I_t: i16" in code  # input argument
        assert "let _tanh_lut0_arg" in code  # LUT statement inside step

    def _transcendental_neuron(self) -> EquationNeuron:
        return from_equations(
            "dv/dt = 0.1*(exp(v) - v) + I",
            threshold="tanh(v) > 0.5",
            reset="v = 0",
            init=dict(v=0.0),
            dt=0.5,
        )

    def test_neuron_c_deriv_and_threshold_statements(self) -> None:
        """Check that the C neuron kernel emits LUT statements for derivative and threshold."""
        code = generate_bittrue_kernel_from_neuron(
            self._transcendental_neuron(), "sc_tr", function_lowering="lut-v1"
        )
        assert "_exp_lut0_arg" in code
        assert "_tanh_lut" in code

    def test_neuron_rust_deriv_and_threshold_statements(self) -> None:
        """Check that the Rust neuron kernel emits LUT statements for derivative and threshold."""
        code = generate_bittrue_kernel_from_neuron(
            self._transcendental_neuron(), "sc_tr", language="rust", function_lowering="lut-v1"
        )
        assert "let _exp_lut0_arg" in code
        assert "_tanh_lut" in code

    def test_the_default_computes_both_functions_without_a_table(self) -> None:
        """Check that both languages compute derivative and threshold with function units."""
        for language, word in (("c", "int64_t"), ("rust", "i64")):
            code = generate_bittrue_kernel_from_neuron(
                self._transcendental_neuron(), "sc_tr", language=language
            )
            assert "_lut" not in code and word in code
