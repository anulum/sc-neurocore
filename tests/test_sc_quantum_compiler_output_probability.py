# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Output of the compiled multiplication

"""The output qubit of a compiled multiplication is 1 with the product of both probabilities."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.quantum.sc_quantum_compiler import compile_sc_multiply


@pytest.mark.parametrize(
    ("p_a", "p_b"),
    [(0.6, 0.4), (0.4, 0.6), (0.0, 0.8), (0.8, 0.0), (1.0, 0.3), (0.3, 1.0), (1.0, 1.0)],
)
def test_the_output_is_the_product_of_both_probabilities(p_a: float, p_b: float) -> None:
    """Neither operand is ignored, and their order does not matter.

    Parameters
    ----------
    p_a : float
        First probability.
    p_b : float
        Second probability.
    """
    circuit = compile_sc_multiply(p_a, p_b)
    np.testing.assert_allclose(circuit.output_probability(), p_a * p_b, atol=1e-12)
    np.testing.assert_allclose(np.abs(circuit.simulate()[3]) ** 2, p_a * p_b, atol=1e-12)


def test_the_first_qubit_keeps_the_first_probability() -> None:
    """The control is not disturbed by the rotation it controls."""
    state = np.abs(compile_sc_multiply(0.6, 0.7).simulate()) ** 2
    np.testing.assert_allclose(state[1] + state[3], 0.6, atol=1e-12)
