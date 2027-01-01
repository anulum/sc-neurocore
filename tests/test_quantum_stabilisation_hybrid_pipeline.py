# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Values, gradients and noise of the trainable circuit

"""The trainable circuit against closed formulas, without and with a noise model."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from sc_neurocore.quantum.hybrid_pipeline import HybridQuantumClassicalPipeline
from sc_neurocore.quantum.noise_models import HeronR2NoiseModel, HeronR2NoiseParams
from sc_neurocore.quantum.param_shift import parameter_shift_gradient


def _noise(**errors: float) -> HeronR2NoiseModel:
    """Return a model that holds only the named errors, and qubits that never relax."""
    none = {"single_qubit_error": 0.0, "cx_error": 0.0, "readout_0to1": 0.0, "readout_1to0": 0.0}
    none |= {"t1_us": np.inf, "t2_us": np.inf}
    return HeronR2NoiseModel(HeronR2NoiseParams(**(none | errors)))


@pytest.mark.parametrize("angles", [(0.0, 0.0), (0.4, 1.1), (np.pi, 0.3), (-2.0, 5.0)])
def test_two_qubits_give_the_cosine_of_the_second_angle(angles: tuple[float, float]) -> None:
    """A CNOT turns Z on the second qubit into Z on both, so only the second angle counts."""
    pipe = HybridQuantumClassicalPipeline(n_qubits=2, n_layers=1)
    assert pipe.circuit(np.array(angles)) == pytest.approx(np.cos(angles[1]), abs=1e-12)


def test_three_qubits_and_two_layers_match_the_gates_applied_one_by_one() -> None:
    """Qubit 0 is the highest bit, in the rotations as in the chain of CNOT gates."""
    angles = np.array([[0.3, 1.2, -0.7], [2.1, 0.4, 0.9]])
    state = np.zeros((2, 2, 2))
    state[0, 0, 0] = 1.0
    for layer in angles:
        for axis, angle in enumerate(layer):
            c, s = np.cos(angle / 2), np.sin(angle / 2)
            state = np.moveaxis(np.tensordot([[c, -s], [s, c]], state, (1, axis)), 0, axis)
        state[1] = state[1, ::-1].copy()
        state[:, 1] = state[:, 1, ::-1].copy()
    z = np.array([1.0, -1.0])
    expected = np.einsum("abc,a,b,c->", state**2, z, z, z)
    pipe = HybridQuantumClassicalPipeline(n_qubits=3, n_layers=2)
    assert pipe.circuit(angles.ravel()) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("layout", [(1, 2), (2, 1), (3, 2)])
def test_a_noise_model_without_errors_changes_nothing(layout: tuple[int, int]) -> None:
    """The density matrix gives the value of the state vector."""
    angles = np.linspace(-1.0, 2.0, layout[0] * layout[1])
    clean = HybridQuantumClassicalPipeline(*layout).circuit(angles)
    noisy = HybridQuantumClassicalPipeline(*layout, noise_model=_noise()).circuit(angles)
    assert noisy == pytest.approx(clean, abs=1e-12)


def test_gate_errors_shrink_the_value_by_the_factors_of_their_channels() -> None:
    """A depolarising channel of strength p multiplies Z by 1 - 4 p / 3, one factor a qubit."""
    model = _noise(single_qubit_error=0.03, cx_error=0.19)
    pipe = HybridQuantumClassicalPipeline(n_qubits=2, n_layers=1, noise_model=model)
    rotation, each_of_two = 1.0 - 4.0 * 0.03 / 3.0, 1.0 - 4.0 * 0.1 / 3.0
    expected = rotation * each_of_two**2 * np.cos(0.8)
    assert pipe.circuit(np.array([0.5, 0.8])) == pytest.approx(expected, abs=1e-12)


def test_readout_errors_exchange_the_bits_with_their_own_probabilities() -> None:
    """A zero is read as one with one probability, a one as zero with the other."""
    model = _noise(readout_0to1=0.1, readout_1to0=0.3)
    pipe = HybridQuantumClassicalPipeline(n_qubits=1, n_layers=1, noise_model=model)
    zero = np.cos(0.45) ** 2
    expected = zero * (1.0 - 2.0 * 0.1) - (1.0 - zero) * (1.0 - 2.0 * 0.3)
    assert pipe.evaluate(np.array([0.9])) == pytest.approx(expected, abs=1e-12)


def test_the_qubit_that_waits_for_a_gate_relaxes() -> None:
    """Of three qubits the last waits for the first CNOT and the first for the second one."""
    pipe = HybridQuantumClassicalPipeline(3, 1, noise_model=_noise(t1_us=10.0, t2_us=5.0))
    assert pipe.noise_model is not None
    pipe.noise_model.params.gate_time_2q_ns = 2000.0
    kept = np.exp(-0.2)
    # The last qubit is excited and decays before its gate, which the two others leave alone.
    assert pipe.circuit(np.array([0.0, 0.0, np.pi])) == pytest.approx(1.0 - 2.0 * kept)
    # The first one is read after its wait, and has excited the two others with its two gates.
    assert pipe.circuit(np.array([np.pi, 0.0, 0.0])) == pytest.approx(1.0 - 2.0 * kept)


def test_two_qubits_have_no_time_to_relax() -> None:
    """Both take part in every CNOT, whose error already holds their relaxation."""
    angles = np.array([0.5, 0.8])
    short = HybridQuantumClassicalPipeline(2, 1, noise_model=_noise(t1_us=0.01, t2_us=0.01))
    assert short.circuit(angles) == pytest.approx(np.cos(0.8), abs=1e-12)


def test_the_parameter_shift_rule_holds_with_noise() -> None:
    """The rule gives the slope of the noisy value too, compared with central differences."""
    pipe = HybridQuantumClassicalPipeline(2, 2, noise_model=HeronR2NoiseModel())
    angles = np.array([0.4, -1.3, 2.2, 0.7])
    step = 1e-5 * np.eye(4)
    slope = [(pipe.circuit(angles + d) - pipe.circuit(angles - d)) / 2e-5 for d in step]
    np.testing.assert_allclose(parameter_shift_gradient(pipe.circuit, angles), slope, atol=1e-8)


def test_training_lowers_the_value_and_noise_keeps_it_from_the_minimum() -> None:
    """Both circuits reach their lowest value, which is -1 only without noise."""
    ends = []
    for model in (None, _noise(single_qubit_error=0.03, cx_error=0.19)):
        pipe = HybridQuantumClassicalPipeline(n_qubits=2, n_layers=1, noise_model=model)
        history, angles = pipe.train(n_steps=300, lr=0.2)
        assert len(history) == 300
        assert history[-1] < history[0]
        ends.append(pipe.evaluate(angles))
    assert ends[0] == pytest.approx(-1.0, abs=1e-6)
    assert ends[1] == pytest.approx(-(1.0 - 0.04) * (1.0 - 0.4 / 3.0) ** 2, abs=1e-6)


def test_a_noise_model_of_another_kind_is_refused() -> None:
    """A name or a number is no noise model."""
    for other in ("heron", 0.01):
        with pytest.raises(TypeError, match="noise_model must be a HeronR2NoiseModel or None"):
            HybridQuantumClassicalPipeline(noise_model=cast(HeronR2NoiseModel, other))
