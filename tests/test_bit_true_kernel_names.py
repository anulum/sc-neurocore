# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Names in the bit-true kernel of a neuron

"""The bit-true kernel of a neuron reads no name that the neuron does not define."""

from __future__ import annotations

from typing import Any

import pytest

from sc_neurocore.compiler.intelligence.bit_true_kernel import (
    KERNEL_METHODS,
    generate_bittrue_kernel,
    generate_bittrue_kernel_from_neuron,
)
from sc_neurocore.compiler.rtl_refusals import RtlCompileRefusal
from sc_neurocore.compiler.verilog_compiler import compile_to_verilog
from sc_neurocore.neurons.equation_builder import EquationNeuron

READS = "the equation reads 'a', which is not a state, a parameter or a constant of this neuron"


def _neuron(**changed: Any) -> EquationNeuron:
    """Build a decaying state that fires above one, with the given parts changed."""
    whole: dict[str, Any] = {
        "equations": {"v": "I - v / tau"},
        "parameters": {"tau": 4.0},
        "state": {"v": 0.0},
        "threshold": "v > 1",
        "reset": {"v": "0"},
        "dt": 0.25,
        "method": "euler",
    }
    return EquationNeuron(**{**whole, **changed})


@pytest.mark.parametrize("language", ["c", "rust"])
@pytest.mark.parametrize(
    "changed",
    [
        *({"equations": {"v": "a - v / tau"}, "method": method} for method in KERNEL_METHODS),
        {"threshold": "v > a"},
        {"reset": {"v": "a"}},
        {"spike_value": "v + a"},
        {"threshold": None, "detection": "poisson", "probability_expression": "v * a"},
        {"threshold": None, "detection": "escape_rate", "rate_expression": "exp(v - a)"},
    ],
    ids=[*KERNEL_METHODS, "threshold", "reset", "spike value", "probability", "rate"],
)
def test_the_kernel_and_the_rtl_refuse_the_same_name(
    language: str, changed: dict[str, Any]
) -> None:
    """Neither generator writes an identifier that nothing declares."""
    neuron = _neuron(**changed)
    with pytest.raises(RtlCompileRefusal) as kernel:
        generate_bittrue_kernel_from_neuron(neuron, "unit", language=language)
    assert str(kernel.value) == f"{READS}; the kernel has no value for it"
    with pytest.raises(RtlCompileRefusal) as rtl:
        compile_to_verilog(neuron, "unit")
    assert str(rtl.value) == f"{READS}; the RTL has no signal for it"


@pytest.mark.parametrize("language", ["c", "rust"])
def test_every_name_that_the_neuron_defines_is_read(language: str) -> None:
    """The current, a constant of the language and the state before the step stay valid."""
    neuron = _neuron(
        equations={"v": "I * pi - v / tau"}, threshold="v_prev < 1 < v", reset={"v": "v - tau"}
    )
    source = generate_bittrue_kernel_from_neuron(neuron, "unit", language=language)
    assert "unit" in source


@pytest.mark.parametrize("language", ["c", "rust"])
def test_a_kernel_of_one_expression_takes_a_free_name_as_an_argument(language: str) -> None:
    """Only a whole neuron has no place for a further input."""
    source = generate_bittrue_kernel("unit", {"v": "a - v"}, language=language)
    assert ("int16_t a" if language == "c" else "a: i16") in source
