# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Compiled dense layers

"""A compiled layer reports the products of its weights and the simulation of its circuits."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.quantum.sc_quantum_compiler import (
    compile_sc_layer,
    compile_sc_multiply,
    prob_to_ry_angle,
)


def test_a_neuron_reports_its_angles_and_both_outputs() -> None:
    """The first neuron holds one pair of angles per input and the mean of the products."""
    first, second = compile_sc_layer(np.array([[0.5, 0.3], [0.8, 0.2]]), np.array([0.6, 0.4]))
    assert (first["neuron_idx"], second["neuron_idx"]) == (0, 1)
    assert first["ry_angles"] == [
        (prob_to_ry_angle(0.6), prob_to_ry_angle(0.5)),
        (prob_to_ry_angle(0.4), prob_to_ry_angle(0.3)),
    ]
    np.testing.assert_allclose(first["expected_output"], (0.6 * 0.5 + 0.4 * 0.3) / 2, atol=1e-12)


def test_the_quantum_output_is_the_mean_of_the_simulated_circuits() -> None:
    """The simulated value equals the mean over the circuits and agrees with the products."""
    generator = np.random.default_rng(42)
    weights, inputs = generator.uniform(size=(4, 6)), generator.uniform(size=6)
    for row, neuron in zip(weights, compile_sc_layer(weights, inputs), strict=True):
        circuits = [
            compile_sc_multiply(x, w).output_probability() for x, w in zip(inputs, row, strict=True)
        ]
        np.testing.assert_allclose(neuron["quantum_output"], np.mean(circuits), atol=1e-12)
        np.testing.assert_allclose(neuron["quantum_output"], neuron["expected_output"], atol=1e-12)


def test_values_outside_the_unit_interval_are_clipped() -> None:
    """A weight above one counts as one and a negative input as zero."""
    (neuron,) = compile_sc_layer(np.array([[1.5, 0.5]]), np.array([0.5, -1.0]))
    np.testing.assert_allclose(neuron["expected_output"], 0.25, atol=1e-12)
    np.testing.assert_allclose(neuron["quantum_output"], 0.25, atol=1e-12)


@pytest.mark.parametrize("inputs", [[0.5], [0.5, 0.5, 0.5]])
def test_inputs_that_do_not_fit_the_weights_are_refused(inputs: list[float]) -> None:
    """A missing or a surplus input is an error, not a value left out.

    Parameters
    ----------
    inputs : list[float]
        Input probabilities for a layer with two inputs.
    """
    with pytest.raises(ValueError, match="zip"):
        compile_sc_layer(np.array([[0.5, 0.5]]), np.array(inputs))
